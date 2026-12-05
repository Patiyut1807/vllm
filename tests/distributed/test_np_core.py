# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests and loopback latency benchmark for np_core."""

from __future__ import annotations

import hashlib
import logging
import socket
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable

import pytest
import torch

from np_core import (
    HEADER_SIZE,
    MAGIC,
    ConnectionClosedError,
    DTypeCode,
    NPTransport,
    OpCode,
    PacketHeader,
    ProtocolError,
    ReqIdMismatchError,
    TransportTimeoutError,
    deserialize_tensors,
    hash_req_id,
    pack_control_header,
    pack_header,
    parse_address,
    serialize_forward_packet,
    tensor_to_bytes,
    unpack_header,
)

logger = logging.getLogger(__name__)


def _assert_bit_exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().view(torch.uint8),
        expected.contiguous().view(torch.uint8),
    )


def _start_echo_worker(
    host_return_addr: str,
    transform: Callable[
        [torch.Tensor, torch.Tensor | None],
        tuple[torch.Tensor, torch.Tensor | None],
    ]
    | None = None,
) -> tuple[NPTransport, threading.Event, threading.Thread, list[Exception]]:
    """Run a loopback worker echoing FORWARD and replying to PING."""
    worker = NPTransport(
        next_device=host_return_addr,
        listen_addr="127.0.0.1:0",
        timeout=0.5,
    )
    stop_event = threading.Event()
    errors: list[Exception] = []

    def _loop() -> None:
        try:
            while not stop_event.is_set():
                try:
                    header, payload = worker.recv_packet()
                except TransportTimeoutError:
                    continue
                if header.op_code == OpCode.PING:
                    worker.reply_ping(header.req_id)
                elif header.op_code == OpCode.FORWARD:
                    if transform is None:
                        worker.send_packet(header, payload)
                    else:
                        h, r = deserialize_tensors(header, payload, ndim=2)
                        h_out, r_out = transform(h, r)
                        worker.send_tensor(
                            req_id=header.req_id,
                            seq_pos=header.seq_pos,
                            hidden_states=h_out,
                            residual=r_out,
                        )
                elif header.op_code == OpCode.CLEAR_KV:
                    continue
        except Exception as exc:
            if not stop_event.is_set():
                errors.append(exc)

    thread = threading.Thread(target=_loop, daemon=True)
    thread.start()
    return worker, stop_event, thread, errors


def test_import_np_core_has_no_vllm_or_cuda_side_effects() -> None:
    """Importing np_core must not import vllm or require CUDA."""
    code = (
        "import sys, np_core; "
        "assert 'vllm' not in sys.modules; "
        "assert np_core.HEADER_SIZE == 27; "
        "assert np_core.MAGIC == 0x4E503031"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_header_binary_layout_exact_offsets() -> None:
    """Verify the 27-byte little-endian header fields at exact byte offsets."""
    assert HEADER_SIZE == 27
    header = PacketHeader(
        op_code=OpCode.FORWARD,
        req_id=0x0123456789ABCDEF,
        seq_pos=42,
        dtype=DTypeCode.BFLOAT16,
        seq_len=2048,
        hidden_dim=8192,
        has_residual=True,
    )
    raw = pack_header(header)
    assert len(raw) == 27

    assert int.from_bytes(raw[0:4], "little") == MAGIC
    assert raw[4] == 0x01
    assert int.from_bytes(raw[5:13], "little") == 0x0123456789ABCDEF
    assert int.from_bytes(raw[13:17], "little") == 42
    assert raw[17] == 1  # bfloat16
    assert int.from_bytes(raw[18:22], "little") == 2048
    assert int.from_bytes(raw[22:26], "little") == 8192
    assert raw[26] == 1

    unpacked = unpack_header(raw)
    assert unpacked == header
    assert unpacked.payload_nbytes == 2048 * 8192 * 2 * 2


def test_hash_req_id_deterministic_and_validated() -> None:
    """hash_req_id produces a deterministic uint64 independent of PYTHONHASHSEED."""
    expected = int.from_bytes(
        hashlib.blake2b(b"cmpl-req-42", digest_size=8).digest(), "little"
    )
    assert hash_req_id("cmpl-req-42") == expected
    assert hash_req_id("cmpl-req-42") == hash_req_id("cmpl-req-42")
    assert hash_req_id("cmpl-req-42") != hash_req_id("cmpl-req-43")
    assert hash_req_id(0) == 0
    assert hash_req_id((1 << 64) - 1) == (1 << 64) - 1

    with pytest.raises(ProtocolError):
        hash_req_id(-1)
    with pytest.raises(ProtocolError):
        hash_req_id(1 << 64)
    with pytest.raises(TypeError):
        hash_req_id(True)  # type: ignore[arg-type]


def test_header_validation_rejects_malformed_packets() -> None:
    """Malformed header fields and payload lengths raise ProtocolError."""
    valid = bytearray(
        pack_header(
            PacketHeader(
                op_code=OpCode.FORWARD,
                req_id=1,
                seq_pos=0,
                dtype=DTypeCode.FLOAT16,
                seq_len=1,
                hidden_dim=4,
                has_residual=False,
            )
        )
    )

    # Wrong length
    with pytest.raises(ProtocolError, match="length"):
        unpack_header(valid[:-1])

    # Malformed magic
    bad_magic = bytearray(valid)
    bad_magic[0:4] = (0xDEADBEEF).to_bytes(4, "little")
    with pytest.raises(ProtocolError, match="magic"):
        unpack_header(bad_magic)

    # Unknown op_code
    bad_op = bytearray(valid)
    bad_op[4] = 0x99
    with pytest.raises(ProtocolError, match="op_code"):
        unpack_header(bad_op)

    # Unknown dtype
    bad_dtype = bytearray(valid)
    bad_dtype[17] = 7
    with pytest.raises(ProtocolError, match="dtype"):
        unpack_header(bad_dtype)

    # Invalid has_residual flag
    bad_res = bytearray(valid)
    bad_res[26] = 2
    with pytest.raises(ProtocolError, match="has_residual"):
        unpack_header(bad_res)

    # Non-zero dims on control packet
    bad_ctrl = bytearray(pack_control_header(OpCode.CLEAR_KV, req_id=5))
    bad_ctrl[18:22] = (1).to_bytes(4, "little")
    with pytest.raises(ProtocolError, match="Control packet"):
        unpack_header(bad_ctrl)

    # Payload byte size mismatch
    header = unpack_header(valid)
    with pytest.raises(ProtocolError, match="Payload size mismatch"):
        deserialize_tensors(header, b"\x00" * (header.payload_nbytes - 2))


def test_parse_address_validation() -> None:
    assert parse_address("127.0.0.1:29500") == ("127.0.0.1", 29500)
    assert parse_address("[::1]:29501") == ("::1", 29501)
    assert parse_address("0.0.0.0:0", allow_ephemeral_port=True) == ("0.0.0.0", 0)

    with pytest.raises(ValueError):
        parse_address("127.0.0.1:0", allow_ephemeral_port=False)
    with pytest.raises(ValueError):
        parse_address("no-port")
    with pytest.raises(ValueError):
        parse_address("127.0.0.1:99999")


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["fp16", "bf16", "fp32"],
)
@pytest.mark.parametrize("has_residual", [False, True], ids=["no_res", "with_res"])
@pytest.mark.parametrize(
    "shape,recv_ndim",
    [
        ((1, 1, 8192), 3),
        ((1, 8192), 2),
        ((16, 4096), 2),
    ],
    ids=["3d_decode_8192", "2d_decode_8192", "2d_prefill_16x4096"],
)
def test_tcp_roundtrip_bit_exact(
    dtype: torch.dtype,
    has_residual: bool,
    shape: tuple[int, ...],
    recv_ndim: int,
) -> None:
    """Verify bit-exact roundtrip over 127.0.0.1 across dtypes, shapes, and residual."""
    torch.manual_seed(0)
    hidden = torch.randn(shape, dtype=dtype)
    # Inject special values to confirm bit-exact bfloat16/float16/float32 transfer.
    hidden.reshape(-1)[0] = float("-0.0")
    hidden.reshape(-1)[1] = float("inf")
    residual = torch.randn(shape, dtype=dtype) if has_residual else None

    with NPTransport(listen_addr="127.0.0.1:0", timeout=5.0) as receiver:
        assert receiver.bound_address_str is not None
        with NPTransport(next_device=receiver.bound_address_str, timeout=5.0) as sender:
            received: list[tuple[torch.Tensor, torch.Tensor | None]] = []
            recv_err: list[Exception] = []

            def _recv() -> None:
                try:
                    received.append(
                        receiver.recv_tensor(req_id="req-roundtrip", ndim=recv_ndim)
                    )
                except Exception as exc:
                    recv_err.append(exc)

            t = threading.Thread(target=_recv)
            t.start()
            sender.send_tensor(
                req_id="req-roundtrip",
                seq_pos=7,
                hidden_states=hidden,
                residual=residual,
            )
            t.join(timeout=5.0)

            assert not recv_err
            assert len(received) == 1
            out_h, out_r = received[0]
            _assert_bit_exact(out_h, hidden)
            if has_residual:
                assert out_r is not None and residual is not None
                _assert_bit_exact(out_r, residual)
            else:
                assert out_r is None


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["fp16", "bf16", "fp32"],
)
@pytest.mark.parametrize("has_residual", [False, True], ids=["no_res", "with_res"])
def test_tcp_roundtrip_large_prefill_2048x8192(
    dtype: torch.dtype,
    has_residual: bool,
) -> None:
    """Verify bit-exact transfer of prefill (1, 2048, 8192) tensors (~32–128 MB)."""
    torch.manual_seed(1)
    hidden = torch.randn((1, 2048, 8192), dtype=dtype)
    residual = torch.randn((1, 2048, 8192), dtype=dtype) if has_residual else None

    with NPTransport(listen_addr="127.0.0.1:0", timeout=15.0) as receiver:
        assert receiver.bound_address_str is not None
        with NPTransport(
            next_device=receiver.bound_address_str, timeout=15.0
        ) as sender:
            result: list[tuple[torch.Tensor, torch.Tensor | None]] = []
            errors: list[Exception] = []

            def _recv() -> None:
                try:
                    result.append(receiver.recv_tensor(req_id=99, ndim=3))
                except Exception as exc:
                    errors.append(exc)

            t = threading.Thread(target=_recv)
            t.start()
            sender.send_tensor(
                req_id=99,
                seq_pos=0,
                hidden_states=hidden,
                residual=residual,
            )
            t.join(timeout=15.0)

            assert not errors
            assert len(result) == 1
            out_h, out_r = result[0]
            _assert_bit_exact(out_h, hidden)
            if has_residual:
                assert out_r is not None and residual is not None
                _assert_bit_exact(out_r, residual)
            else:
                assert out_r is None


def test_optional_dtype_conversion_on_send_and_recv() -> None:
    """Send/recv dtype conversion hooks cast tensors cleanly for MPS compatibility."""
    torch.manual_seed(2)
    hidden_bf16 = torch.randn((4, 64), dtype=torch.bfloat16)
    res_bf16 = torch.randn((4, 64), dtype=torch.bfloat16)

    with NPTransport(listen_addr="127.0.0.1:0", timeout=5.0) as receiver:
        assert receiver.bound_address_str is not None
        with NPTransport(
            next_device=receiver.bound_address_str,
            timeout=5.0,
            send_dtype=torch.float16,
        ) as sender:
            # Send bf16 cast to fp16 on wire; receive cast to fp32 on target.
            out_holder: list[tuple[torch.Tensor, torch.Tensor | None]] = []

            def _recv() -> None:
                out_holder.append(
                    receiver.recv_tensor(req_id="dtype-cast", dtype=torch.float32)
                )

            t = threading.Thread(target=_recv)
            t.start()
            sender.send_tensor("dtype-cast", 0, hidden_bf16, res_bf16)
            t.join(timeout=5.0)

            out_h, out_r = out_holder[0]
            assert out_r is not None
            _assert_bit_exact(out_h, hidden_bf16.to(torch.float16).to(torch.float32))
            _assert_bit_exact(out_r, res_bf16.to(torch.float16).to(torch.float32))


def test_control_packets_clear_kv_and_ping() -> None:
    """Verify Clear KV Cache (0x02) and Ping (0x03) control packets over TCP."""
    received_headers: list[tuple[PacketHeader, bytearray]] = []

    with NPTransport(listen_addr="127.0.0.1:0", timeout=5.0) as server:
        assert server.bound_address_str is not None
        done = threading.Event()

        def _serve() -> None:
            # Expect Ping, reply Ping, then expect Clear KV Cache.
            h1, p1 = server.recv_packet()
            received_headers.append((h1, p1))
            server.reply_ping(h1.req_id)

            h2, p2 = server.recv_packet()
            received_headers.append((h2, p2))
            done.set()

        t = threading.Thread(target=_serve)
        t.start()

        with NPTransport(next_device=server.bound_address_str, timeout=5.0) as client:
            rtt = client.ping(req_id="health-check")
            assert rtt > 0.0
            client.send_clear_kv("req-to-evict")

        assert done.wait(timeout=5.0)
        t.join(timeout=5.0)

    assert len(received_headers) == 2
    ping_h, ping_p = received_headers[0]
    assert ping_h.op_code == OpCode.PING
    assert ping_h.req_id == hash_req_id("health-check")
    assert ping_h.seq_len == 0
    assert ping_h.hidden_dim == 0
    assert not ping_h.has_residual
    assert len(ping_p) == 0

    clear_h, clear_p = received_headers[1]
    assert clear_h.op_code == OpCode.CLEAR_KV
    assert clear_h.req_id == hash_req_id("req-to-evict")
    assert clear_h.seq_len == 0
    assert clear_h.hidden_dim == 0
    assert not clear_h.has_residual
    assert len(clear_p) == 0


def test_req_id_mismatch_and_malformed_magic_over_tcp() -> None:
    """Verify req_id mismatch and bad magic raise protocol errors over TCP."""
    with NPTransport(listen_addr="127.0.0.1:0", timeout=5.0) as server:
        assert server.bound_address_str is not None
        host, port = server.bound_addr  # type: ignore[misc]

        # 1. req_id mismatch
        with NPTransport(next_device=server.bound_address_str, timeout=5.0) as client:
            client.send_tensor(
                req_id="actual-req",
                seq_pos=0,
                hidden_states=torch.zeros((2, 8), dtype=torch.float16),
            )
            with pytest.raises(ReqIdMismatchError):
                server.recv_tensor(req_id="expected-req")

        # 2. Malformed magic bytes sent directly on raw TCP socket
        with socket.create_connection((host, port), timeout=5.0) as raw_sock:
            bad_packet = bytearray(pack_control_header(OpCode.PING, req_id=1))
            bad_packet[0:4] = b"BAD!"
            raw_sock.sendall(bad_packet)
            with pytest.raises(ProtocolError, match="magic"):
                server.recv_packet()


def test_partial_tcp_reads_and_coalesced_packets() -> None:
    """Framing handles fragmented writes and coalesced back-to-back packets."""
    h1 = torch.randn((2, 16), dtype=torch.bfloat16)
    r1 = torch.randn((2, 16), dtype=torch.bfloat16)
    h2 = torch.randn((3, 16), dtype=torch.float16)
    _, pkt1 = serialize_forward_packet("frag-1", 0, h1, r1)
    _, pkt2 = serialize_forward_packet("frag-2", 2, h2, None)

    with NPTransport(listen_addr="127.0.0.1:0", timeout=5.0) as server:
        assert server.bound_addr is not None
        host, port = server.bound_addr

        def _send_fragmented_and_coalesced() -> None:
            with socket.create_connection((host, port), timeout=5.0) as raw:
                raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                # Drip-feed first 42 bytes in tiny fragments, then coalesce tail + pkt2.
                split = 42
                for i in range(0, split, 3):
                    raw.sendall(pkt1[i : min(i + 3, split)])
                raw.sendall(pkt1[split:] + pkt2)

        t = threading.Thread(target=_send_fragmented_and_coalesced)
        t.start()

        out_h1, out_r1 = server.recv_tensor(req_id="frag-1", ndim=2)
        out_h2, out_r2 = server.recv_tensor(req_id="frag-2", ndim=2)
        t.join(timeout=5.0)

        _assert_bit_exact(out_h1, h1)
        assert out_r1 is not None
        _assert_bit_exact(out_r1, r1)
        _assert_bit_exact(out_h2, h2)
        assert out_r2 is None


def test_loopback_proxy_and_multihop_chain() -> None:
    """Verify Host -> Worker 1 -> Worker 2 -> Host return and Clear KV chain."""
    clear_kv_seen: list[tuple[str, int]] = []
    w2_cleared = threading.Event()

    with NPTransport(listen_addr="127.0.0.1:0", timeout=5.0) as host_rx:
        assert host_rx.bound_address_str is not None

        w2 = NPTransport(
            next_device=host_rx.bound_address_str,
            listen_addr="127.0.0.1:0",
            timeout=0.5,
        )
        assert w2.bound_address_str is not None

        w1 = NPTransport(
            next_device=w2.bound_address_str,
            listen_addr="127.0.0.1:0",
            timeout=0.5,
        )
        assert w1.bound_address_str is not None

        stop = threading.Event()
        errors: list[Exception] = []

        def _run_node(
            node: NPTransport, name: str, delta: float, forward_clear: bool
        ) -> None:
            try:
                while not stop.is_set():
                    try:
                        header, payload = node.recv_packet()
                    except TransportTimeoutError:
                        continue
                    if header.op_code == OpCode.PING:
                        node.reply_ping(header.req_id)
                    elif header.op_code == OpCode.CLEAR_KV:
                        clear_kv_seen.append((name, header.req_id))
                        if forward_clear:
                            node.send_clear_kv(header.req_id)
                        else:
                            w2_cleared.set()
                    elif header.op_code == OpCode.FORWARD:
                        h, r = deserialize_tensors(header, payload, ndim=2)
                        assert r is not None
                        node.send_tensor(
                            req_id=header.req_id,
                            seq_pos=header.seq_pos,
                            hidden_states=h + delta,
                            residual=r + delta,
                        )
            except Exception as exc:
                if not stop.is_set():
                    errors.append(exc)

        t1 = threading.Thread(target=_run_node, args=(w1, "w1", 1.0, True), daemon=True)
        t2 = threading.Thread(
            target=_run_node, args=(w2, "w2", 2.0, False), daemon=True
        )
        t1.start()
        t2.start()

        try:
            with NPTransport(next_device=w1.bound_address_str, timeout=5.0) as host_tx:
                assert host_tx.ping("chain-ping") > 0.0
                h_in = torch.ones((4, 32), dtype=torch.bfloat16)
                r_in = torch.full((4, 32), 5.0, dtype=torch.bfloat16)
                host_tx.send_tensor("chain-req", 0, h_in, r_in)

                h_out, r_out = host_rx.recv_tensor(req_id="chain-req", ndim=2)
                assert r_out is not None
                _assert_bit_exact(h_out, h_in + 3.0)
                _assert_bit_exact(r_out, r_in + 3.0)

                host_tx.send_clear_kv("chain-req")
                assert w2_cleared.wait(timeout=5.0)
        finally:
            stop.set()
            t1.join(timeout=2.0)
            t2.join(timeout=2.0)
            w1.close()
            w2.close()

    assert not errors
    expected_id = hash_req_id("chain-req")
    assert clear_kv_seen == [("w1", expected_id), ("w2", expected_id)]


def test_persistent_reconnect_and_timeout() -> None:
    """Verify automatic reconnect after peer restart and timeout on idle recv."""
    with (
        NPTransport(listen_addr="127.0.0.1:0", timeout=0.05) as idle_server,
        pytest.raises(TransportTimeoutError),
    ):
        idle_server.recv_packet()

    server = NPTransport(listen_addr="127.0.0.1:0", timeout=5.0)
    assert server.bound_address_str is not None
    server_addr = server.bound_address_str
    try:
        with NPTransport(
            next_device=server_addr,
            timeout=5.0,
            max_reconnect_attempts=2,
        ) as client:
            h1 = torch.ones((1, 8), dtype=torch.float32)
            client.send_tensor("recon-1", 0, h1)
            out1, _ = server.recv_tensor("recon-1")
            _assert_bit_exact(out1, h1)

            # Simulate a full worker restart on the same address.
            server.close()
            server = NPTransport(listen_addr=server_addr, timeout=5.0)

            def _reply_once() -> None:
                hdr, _ = server.recv_packet()
                assert hdr.op_code == OpCode.PING
                server.reply_ping(hdr.req_id)

            t = threading.Thread(target=_reply_once)
            t.start()
            rtt = client.ping("recon-ping")
            t.join(timeout=5.0)
            assert rtt > 0.0
    finally:
        server.close()


def test_truncated_payload_raises_connection_closed() -> None:
    """Truncated packet mid-payload raises ConnectionClosedError rather than hanging."""
    h = torch.randn((4, 32), dtype=torch.float16)
    _, full_pkt = serialize_forward_packet("trunc", 0, h)

    with NPTransport(listen_addr="127.0.0.1:0", timeout=5.0) as server:
        assert server.bound_addr is not None
        host, port = server.bound_addr
        with socket.create_connection((host, port), timeout=5.0) as raw:
            raw.sendall(full_pkt[:-10])
        with pytest.raises(ConnectionClosedError):
            server.recv_packet()


def test_tensor_to_bytes_preserves_bfloat16_bits() -> None:
    """tensor_to_bytes produces bit-exact raw bytes without NumPy."""
    t = torch.randn((3, 17), dtype=torch.bfloat16)
    raw = tensor_to_bytes(t)
    assert len(raw) == 3 * 17 * 2
    header = PacketHeader(
        op_code=OpCode.FORWARD,
        req_id=1,
        seq_pos=0,
        dtype=DTypeCode.BFLOAT16,
        seq_len=3,
        hidden_dim=17,
        has_residual=False,
    )
    out, res = deserialize_tensors(header, raw, ndim=2)
    assert res is None
    _assert_bit_exact(out, t)


def test_loopback_latency_benchmark(caplog: pytest.LogCaptureFixture) -> None:
    """Measure and log loopback RTT for decode (1,1,8192) and prefill (1,2048,8192)."""
    caplog.set_level(logging.INFO)

    with NPTransport(listen_addr="127.0.0.1:0", timeout=15.0) as host_rx:
        assert host_rx.bound_address_str is not None
        worker, stop_event, thread, errors = _start_echo_worker(
            host_rx.bound_address_str
        )
        assert worker.bound_address_str is not None

        try:
            with NPTransport(
                next_device=worker.bound_address_str, timeout=15.0
            ) as host_tx:
                # Warmup connection
                assert host_tx.ping("bench-warmup") > 0.0

                # 1. Decode-sized: (1, 1, 8192) bfloat16 + residual = 32 KB
                dec_h = torch.randn((1, 1, 8192), dtype=torch.bfloat16)
                dec_r = torch.randn((1, 1, 8192), dtype=torch.bfloat16)
                for _ in range(5):
                    host_tx.send_tensor("bench-dec", 0, dec_h, dec_r)
                    host_rx.recv_tensor("bench-dec", ndim=3)

                dec_latencies_ms: list[float] = []
                for step in range(50):
                    t0 = time.perf_counter()
                    host_tx.send_tensor("bench-dec", step, dec_h, dec_r)
                    out_h, out_r = host_rx.recv_tensor("bench-dec", ndim=3)
                    dec_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                _assert_bit_exact(out_h, dec_h)
                assert out_r is not None
                _assert_bit_exact(out_r, dec_r)

                # 2. Prefill-sized: (1, 2048, 8192) bfloat16 + residual = 64 MB
                pre_h = torch.randn((1, 2048, 8192), dtype=torch.bfloat16)
                pre_r = torch.randn((1, 2048, 8192), dtype=torch.bfloat16)
                pre_latencies_ms: list[float] = []
                for step in range(5):
                    t0 = time.perf_counter()
                    host_tx.send_tensor("bench-pre", step, pre_h, pre_r)
                    out_ph, out_pr = host_rx.recv_tensor("bench-pre", ndim=3)
                    pre_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                _assert_bit_exact(out_ph, pre_h)
                assert out_pr is not None
                _assert_bit_exact(out_pr, pre_r)
        finally:
            stop_event.set()
            thread.join(timeout=2.0)
            worker.close()

    assert not errors

    dec_median = statistics.median(dec_latencies_ms)
    dec_min = min(dec_latencies_ms)
    dec_max = max(dec_latencies_ms)
    pre_median = statistics.median(pre_latencies_ms)
    pre_payload_mb = (2048 * 8192 * 2 * 2) / (1024 * 1024)
    # Roundtrip transfers 2x payload over loopback.
    pre_gbps = (pre_payload_mb * 2 / 1024.0) / (pre_median / 1000.0)

    logger.info(
        "NP loopback decode (1,1,8192) bf16+res (32 KiB): "
        "min=%.3f ms, median=%.3f ms, max=%.3f ms",
        dec_min,
        dec_median,
        dec_max,
    )
    logger.info(
        "NP loopback prefill (1,2048,8192) bf16+res (%.1f MiB): "
        "median=%.3f ms (effective bidirectional=%.2f GiB/s)",
        pre_payload_mb,
        pre_median,
        pre_gbps,
    )
    assert any("NP loopback decode" in rec.message for rec in caplog.records)
    assert any("NP loopback prefill" in rec.message for rec in caplog.records)
