# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Binary wire protocol and tensor serialization for Network Parallelism."""

from __future__ import annotations

import ctypes
import hashlib
import struct
from dataclasses import dataclass
from enum import IntEnum

import torch

MAGIC: int = 0x4E503031  # "NP01"
HEADER_FORMAT: str = "<IBQIBIIB"
HEADER_STRUCT: struct.Struct = struct.Struct(HEADER_FORMAT)
HEADER_SIZE: int = HEADER_STRUCT.size  # 27 bytes

_UINT32_MAX: int = (1 << 32) - 1
_UINT64_MAX: int = (1 << 64) - 1


class NPError(Exception):
    """Base exception for Network Parallelism core errors."""


class ProtocolError(NPError):
    """Raised on malformed packets, unsupported types, or framing violations."""


class ReqIdMismatchError(ProtocolError):
    """Raised when a received packet's req_id does not match the expected ID."""


class OpCode(IntEnum):
    """Wire protocol operation codes."""

    FORWARD = 0x01
    CLEAR_KV = 0x02
    PING = 0x03


class DTypeCode(IntEnum):
    """Wire protocol tensor dtype codes."""

    FLOAT16 = 0
    BFLOAT16 = 1
    FLOAT32 = 2


DTYPE_ELEMENT_SIZE: dict[DTypeCode, int] = {
    DTypeCode.FLOAT16: 2,
    DTypeCode.BFLOAT16: 2,
    DTypeCode.FLOAT32: 4,
}

DTYPE_TO_CODE: dict[torch.dtype, DTypeCode] = {
    torch.float16: DTypeCode.FLOAT16,
    torch.bfloat16: DTypeCode.BFLOAT16,
    torch.float32: DTypeCode.FLOAT32,
}

CODE_TO_DTYPE: dict[DTypeCode, torch.dtype] = {
    DTypeCode.FLOAT16: torch.float16,
    DTypeCode.BFLOAT16: torch.bfloat16,
    DTypeCode.FLOAT32: torch.float32,
}


def hash_req_id(req_id: str | int) -> int:
    """Deterministically map a string or uint64 request ID to a uint64 integer."""
    if isinstance(req_id, bool):
        raise TypeError("req_id must be str or int, not bool")
    if isinstance(req_id, int):
        if not (0 <= req_id <= _UINT64_MAX):
            raise ProtocolError(
                f"Integer req_id must fit in uint64 [0, {_UINT64_MAX}], got {req_id}"
            )
        return req_id
    if isinstance(req_id, str):
        digest = hashlib.blake2b(req_id.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, byteorder="little", signed=False)
    raise TypeError(f"req_id must be str or int, got {type(req_id).__name__}")


def dtype_to_code(dtype: torch.dtype) -> DTypeCode:
    """Convert a torch.dtype to its wire DTypeCode."""
    code = DTYPE_TO_CODE.get(dtype)
    if code is None:
        raise ProtocolError(f"Unsupported wire dtype: {dtype}")
    return code


def code_to_dtype(code: int) -> torch.dtype:
    """Convert a wire dtype code to its torch.dtype."""
    try:
        dtype_code = DTypeCode(code)
    except ValueError as exc:
        raise ProtocolError(f"Unknown wire dtype code: {code}") from exc
    return CODE_TO_DTYPE[dtype_code]


@dataclass(frozen=True, slots=True)
class PacketHeader:
    """Parsed 27-byte little-endian NP wire header."""

    op_code: OpCode
    req_id: int = 0
    seq_pos: int = 0
    dtype: DTypeCode = DTypeCode.FLOAT16
    seq_len: int = 0
    hidden_dim: int = 0
    has_residual: bool = False
    magic: int = MAGIC

    @property
    def element_size(self) -> int:
        return DTYPE_ELEMENT_SIZE[self.dtype]

    @property
    def torch_dtype(self) -> torch.dtype:
        return CODE_TO_DTYPE[self.dtype]

    @property
    def tensor_nbytes(self) -> int:
        return self.seq_len * self.hidden_dim * self.element_size

    @property
    def payload_nbytes(self) -> int:
        if self.op_code != OpCode.FORWARD:
            return 0
        return self.tensor_nbytes * (2 if self.has_residual else 1)


def _validate_header_fields(header: PacketHeader) -> None:
    if header.magic != MAGIC:
        raise ProtocolError(
            f"Invalid packet magic: 0x{header.magic:08X} (expected 0x{MAGIC:08X})"
        )
    if not isinstance(header.op_code, OpCode):
        try:
            OpCode(header.op_code)
        except ValueError as exc:
            raise ProtocolError(f"Unknown op_code: {header.op_code}") from exc
    if not isinstance(header.dtype, DTypeCode):
        try:
            DTypeCode(header.dtype)
        except ValueError as exc:
            raise ProtocolError(f"Unknown dtype code: {header.dtype}") from exc
    if not (0 <= header.req_id <= _UINT64_MAX):
        raise ProtocolError(f"req_id out of uint64 range: {header.req_id}")
    if not (0 <= header.seq_pos <= _UINT32_MAX):
        raise ProtocolError(f"seq_pos out of uint32 range: {header.seq_pos}")
    if not (0 <= header.seq_len <= _UINT32_MAX):
        raise ProtocolError(f"seq_len out of uint32 range: {header.seq_len}")
    if not (0 <= header.hidden_dim <= _UINT32_MAX):
        raise ProtocolError(f"hidden_dim out of uint32 range: {header.hidden_dim}")
    if header.op_code != OpCode.FORWARD and (
        header.seq_len != 0 or header.hidden_dim != 0 or header.has_residual
    ):
        raise ProtocolError(
            f"Control packet {header.op_code.name} must have "
            "seq_len=0, hidden_dim=0, has_residual=0"
        )


def pack_header(header: PacketHeader) -> bytes:
    """Pack a PacketHeader into its 27-byte little-endian binary representation."""
    _validate_header_fields(header)
    return HEADER_STRUCT.pack(
        header.magic,
        int(header.op_code),
        header.req_id,
        header.seq_pos,
        int(header.dtype),
        header.seq_len,
        header.hidden_dim,
        1 if header.has_residual else 0,
    )


def pack_control_header(op_code: OpCode, req_id: str | int = 0) -> bytes:
    """Pack a 27-byte control packet header (Clear KV Cache or Ping)."""
    if op_code == OpCode.FORWARD:
        raise ProtocolError("Use pack_header for FORWARD packets")
    return pack_header(
        PacketHeader(
            op_code=op_code,
            req_id=hash_req_id(req_id),
            seq_pos=0,
            dtype=DTypeCode.FLOAT16,
            seq_len=0,
            hidden_dim=0,
            has_residual=False,
        )
    )


def unpack_header(data: bytes | bytearray | memoryview) -> PacketHeader:
    """Unpack and validate a 27-byte little-endian binary header."""
    if len(data) != HEADER_SIZE:
        raise ProtocolError(
            f"Invalid header length: got {len(data)} bytes, expected {HEADER_SIZE}"
        )
    (
        magic,
        raw_op_code,
        req_id,
        seq_pos,
        raw_dtype,
        seq_len,
        hidden_dim,
        raw_has_residual,
    ) = HEADER_STRUCT.unpack(data)

    if magic != MAGIC:
        raise ProtocolError(
            f"Invalid packet magic: 0x{magic:08X} (expected 0x{MAGIC:08X})"
        )
    try:
        op_code = OpCode(raw_op_code)
    except ValueError as exc:
        raise ProtocolError(f"Unknown op_code: 0x{raw_op_code:02X}") from exc
    try:
        dtype = DTypeCode(raw_dtype)
    except ValueError as exc:
        raise ProtocolError(f"Unknown dtype code: {raw_dtype}") from exc
    if raw_has_residual not in (0, 1):
        raise ProtocolError(
            f"Invalid has_residual flag: {raw_has_residual} (expected 0 or 1)"
        )

    header = PacketHeader(
        op_code=op_code,
        req_id=req_id,
        seq_pos=seq_pos,
        dtype=dtype,
        seq_len=seq_len,
        hidden_dim=hidden_dim,
        has_residual=bool(raw_has_residual),
        magic=magic,
    )
    _validate_header_fields(header)
    return header


def _extract_seq_hidden_dims(tensor: torch.Tensor, name: str) -> tuple[int, int]:
    if tensor.ndim == 2:
        return int(tensor.shape[0]), int(tensor.shape[1])
    if tensor.ndim == 3:
        if tensor.shape[0] != 1:
            raise ProtocolError(
                f"{name} 3D tensor must have batch size 1, "
                f"got shape {tuple(tensor.shape)}"
            )
        return int(tensor.shape[1]), int(tensor.shape[2])
    raise ProtocolError(
        f"{name} must be 2D (seq_len, hidden_dim) or 3D (1, seq_len, hidden_dim), "
        f"got shape {tuple(tensor.shape)}"
    )


def tensor_as_memoryview(
    tensor: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, memoryview]:
    """Return a contiguous CPU tensor and a zero-copy uint8 memoryview of its bytes.

    Callers must keep the returned tensor alive for as long as the memoryview is used.
    """
    target_dtype = dtype if dtype is not None else tensor.dtype
    dtype_to_code(target_dtype)
    cpu_tensor = tensor.detach().to(device="cpu", dtype=target_dtype).contiguous()
    nbytes = cpu_tensor.numel() * cpu_tensor.element_size()
    if nbytes == 0:
        return cpu_tensor, memoryview(b"")
    raw_array = (ctypes.c_uint8 * nbytes).from_address(cpu_tensor.data_ptr())
    return cpu_tensor, memoryview(raw_array)


def tensor_to_bytes(
    tensor: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
) -> bytes:
    """Serialize a torch.Tensor (including bfloat16) to contiguous raw bytes."""
    cpu_tensor, mv = tensor_as_memoryview(tensor, dtype=dtype)
    raw = bytes(mv)
    del cpu_tensor
    return raw


def prepare_forward_buffers(
    req_id: str | int,
    seq_pos: int,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None = None,
    *,
    dtype: torch.dtype | None = None,
) -> tuple[PacketHeader, bytes, list[torch.Tensor], list[memoryview]]:
    """Validate tensors and build zero-copy send buffers for a FORWARD packet.

    Returns `(header, header_bytes, kept_tensors, payload_views)`. Callers must
    keep `kept_tensors` alive until `payload_views` have been transmitted.
    """
    seq_len, hidden_dim = _extract_seq_hidden_dims(hidden_states, "hidden_states")
    wire_dtype = dtype if dtype is not None else hidden_states.dtype
    dtype_code = dtype_to_code(wire_dtype)

    if residual is not None:
        r_seq_len, r_hidden_dim = _extract_seq_hidden_dims(residual, "residual")
        if (r_seq_len, r_hidden_dim) != (seq_len, hidden_dim):
            raise ProtocolError(
                f"residual shape {tuple(residual.shape)} does not match "
                f"hidden_states shape {tuple(hidden_states.shape)}"
            )
        if dtype is None and residual.dtype != hidden_states.dtype:
            raise ProtocolError(
                f"residual dtype {residual.dtype} does not match "
                f"hidden_states dtype {hidden_states.dtype}"
            )

    header = PacketHeader(
        op_code=OpCode.FORWARD,
        req_id=hash_req_id(req_id),
        seq_pos=seq_pos,
        dtype=dtype_code,
        seq_len=seq_len,
        hidden_dim=hidden_dim,
        has_residual=residual is not None,
    )
    header_bytes = pack_header(header)

    h_cpu, h_mv = tensor_as_memoryview(hidden_states, dtype=wire_dtype)
    kept_tensors = [h_cpu]
    payload_views = [h_mv]

    if residual is not None:
        r_cpu, r_mv = tensor_as_memoryview(residual, dtype=wire_dtype)
        kept_tensors.append(r_cpu)
        payload_views.append(r_mv)

    return header, header_bytes, kept_tensors, payload_views


def serialize_forward_packet(
    req_id: str | int,
    seq_pos: int,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None = None,
    *,
    dtype: torch.dtype | None = None,
) -> tuple[PacketHeader, bytes]:
    """Serialize a FORWARD packet into `(header, full_packet_bytes)`."""
    header, header_bytes, kept_tensors, payload_views = prepare_forward_buffers(
        req_id=req_id,
        seq_pos=seq_pos,
        hidden_states=hidden_states,
        residual=residual,
        dtype=dtype,
    )
    parts: list[bytes | memoryview] = [header_bytes, *payload_views]
    packet = b"".join(parts)
    del kept_tensors
    return header, packet


def deserialize_tensors(
    header: PacketHeader,
    payload: bytes | bytearray | memoryview,
    *,
    target_dtype: torch.dtype | None = None,
    ndim: int = 2,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Deserialize `(hidden_states, residual)` from a FORWARD packet payload."""
    if header.op_code != OpCode.FORWARD:
        raise ProtocolError(
            f"Cannot deserialize tensors from {header.op_code.name} packet"
        )
    if ndim not in (2, 3):
        raise ProtocolError(f"ndim must be 2 or 3, got {ndim}")

    expected_nbytes = header.payload_nbytes
    if len(payload) != expected_nbytes:
        raise ProtocolError(
            f"Payload size mismatch: got {len(payload)} bytes, "
            f"expected {expected_nbytes} bytes"
        )

    wire_dtype = header.torch_dtype
    out_dtype = target_dtype if target_dtype is not None else wire_dtype
    if target_dtype is not None:
        dtype_to_code(target_dtype)

    shape: tuple[int, ...] = (
        (header.seq_len, header.hidden_dim)
        if ndim == 2
        else (1, header.seq_len, header.hidden_dim)
    )
    tensor_nbytes = header.tensor_nbytes

    residual: torch.Tensor | None = None
    if tensor_nbytes == 0:
        hidden_states = torch.empty(shape, dtype=out_dtype)
        if header.has_residual:
            residual = torch.empty(shape, dtype=out_dtype)
        return hidden_states, residual

    # PyTorch warns if frombuffer wraps a read-only buffer; share memory
    # zero-copy when given a writable bytearray/memoryview, otherwise copy once.
    buf: bytearray | memoryview
    if isinstance(payload, bytearray) or (
        isinstance(payload, memoryview) and not payload.readonly
    ):
        buf = payload
    else:
        buf = bytearray(payload)

    hidden_states = (
        torch.frombuffer(buf, dtype=torch.uint8, count=tensor_nbytes, offset=0)
        .view(wire_dtype)
        .reshape(shape)
    )
    if header.has_residual:
        residual = (
            torch.frombuffer(
                buf,
                dtype=torch.uint8,
                count=tensor_nbytes,
                offset=tensor_nbytes,
            )
            .view(wire_dtype)
            .reshape(shape)
        )

    if out_dtype != wire_dtype:
        hidden_states = hidden_states.to(dtype=out_dtype)
        if residual is not None:
            residual = residual.to(dtype=out_dtype)

    return hidden_states, residual
