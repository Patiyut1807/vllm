<!--
TASK_ID: FEAT-001
STATUS: DONE
SPEC_VERSION: 1
ASSIGNEE: agy
BASE_BRANCH: main
WORK_BRANCH: feat/FEAT-001-np-wire-protocol-transport
SPRINT_REPORT: sprints/FEAT-001-agy.md
UPDATED_AT: 2026-12-06T03:35:00+07:00
HANDOFF_NOTE: none
-->

# FEAT-001: Binary Wire Protocol & Raw TCP Transport (`np_core`)

## Overview

Build the standalone, low-latency binary wire protocol and persistent raw TCP transport layer (`np_core`) for Network Parallelism (NP). This package is shared between the vLLM Host (Linux/CUDA) and the standalone remote Worker (macOS Apple Silicon MPS / CPU), so it MUST have **zero dependency on vLLM, CUDA, Triton, or NCCL** (standard library + `torch` only).

## Dependencies

- None (foundational module; `FEAT-002` and `FEAT-004` depend on this).

## Requirements

### 1. Binary Packet Framing (`protocol.py`)

Implement little-endian binary header pack/unpack and contiguous tensor payload serialization matching the following 27-byte header layout:

| Offset | Size (Bytes) | Field | Type / Encoding | Description |
| :--- | :--- | :--- | :--- | :--- |
| 0 | 4 | `magic` | `uint32` (`<I`) | `0x4E503031` (`"NP01"` in ASCII/big-endian hex constant) |
| 4 | 1 | `op_code` | `uint8` (`B`) | `0x01`: Forward, `0x02`: Clear KV Cache, `0x03`: Ping (and optional Ack/Pong or same op_code response) |
| 5 | 8 | `req_id` | `uint64` (`Q`) | Deterministic 64-bit hash of the request ID for remote KV cache lookup |
| 13 | 4 | `seq_pos` | `uint32` (`I`) | Starting token position for RoPE and KV cache write offset |
| 17 | 1 | `dtype` | `uint8` (`B`) | `0`: `torch.float16`, `1`: `torch.bfloat16`, `2`: `torch.float32` |
| 18 | 4 | `seq_len` | `uint32` (`I`) | Number of tokens (`>1` for prefill, `1` for decode) |
| 22 | 4 | `hidden_dim` | `uint32` (`I`) | Hidden state dimension |
| 26 | 1 | `has_residual` | `uint8` (`B`) | `1` if `residual` tensor is appended after `hidden_states`, `0` otherwise |
| 27 | `N` | `payload` | raw bytes | Contiguous raw bytes of `hidden_states`, immediately followed by contiguous raw bytes of `residual` if `has_residual == 1` |

- `struct` format string: `<IBQIBIIB` (total = 27 bytes).
- Provide a helper to hash string `req_id` values deterministically to `uint64` (e.g., BLAKE2b / SHA-256 truncated to 8 bytes — never Python's salted `hash()`).
- Tensor serialization/deserialization:
    - Must handle `torch.bfloat16` natively without relying on NumPy (e.g., via `tensor.contiguous().view(torch.uint8)` / `torch.frombuffer` / `UntypedStorage`), preserving bit-exact representation across machines.
    - Support both 2D `(seq_len, hidden_dim)` (vLLM native shape) and 3D `(1, seq_len, hidden_dim)` shapes cleanly without corrupting `seq_len` / `hidden_dim`.
    - Support optional dtype conversion hook on send/recv (e.g., if a receiver requests a target dtype for Apple Silicon MPS compatibility).
- For control packets (`op_code=0x02` Clear KV Cache, `op_code=0x03` Ping), `payload` length is 0 (`seq_len=0`, `hidden_dim=0`, `has_residual=0`).
- Validate `magic`, `op_code`, `dtype`, and expected payload byte size (`seq_len * hidden_dim * element_size * (2 if has_residual else 1)`) on unpack, raising a clear protocol exception on corruption or mismatch.

### 2. Persistent Raw TCP Transport (`transport.py`)

Implement raw TCP client/server primitives tuned for small low-latency decode packets (~16–32 KB) and larger prefill tensors:

- Socket options:
    - `TCP_NODELAY = 1` on both client and accepted server sockets.
    - Configurable large `SO_SNDBUF` and `SO_RCVBUF` (e.g., 4 MB default, gracefully handling OS caps).
    - `SO_REUSEADDR = 1` on listening sockets.
- Exact byte framing:
    - Loop `recv` / `recv_into` until the exact header (27 bytes) and exact payload (`N` bytes) are read; cleanly detect EOF / peer disconnect.
    - Use `sendall` (or `sendmsg` / memoryview zero-copy writes where practical) to avoid partial-write bugs.
- Transport abstractions:
    - Support the **Loopback Proxy Pattern** (Host sends to `--next-device` and receives returned activations on `--host-device` listener) as well as **multi-hop chaining** (middle worker receives on `--listen` and forwards to `--next-device`, last worker sends back to `--host-device`).
    - Persistent TCP connection management with lazy connect and automatic reconnect on broken pipe / connection reset.
    - High-level methods matching the blueprint interface:
        - `send_tensor(req_id, seq_pos, hidden_states, residual=None)`
        - `recv_tensor(req_id=None)` (verifying `req_id` matches when specified)
        - `send_clear_kv(req_id)`
        - `ping()` / health check
        - Clean `close()` / context manager support.
    - Configurable timeouts so dead peers fail loudly rather than hanging forever.

### 3. Package Placement

- Place `np_core` so that both the vLLM Host and standalone `np_worker` can import it cleanly without triggering vLLM top-level CUDA/extension imports (check repository layout and choose the cleanest importable location, e.g., top-level `np_core/` or a standalone subpackage with zero vLLM side-effect imports).

## Edge Cases & Constraints

- **No vLLM/CUDA imports:** Running `python -c "import np_core"` on a macOS machine without CUDA or compiled vLLM extensions must succeed.
- **`bfloat16` portability:** `tensor.numpy()` fails on `bfloat16` in PyTorch; serialization MUST use byte views (`view(torch.uint8)` / `frombuffer`) so `bf16` transfers bit-exact.
- **Partial TCP reads & coalesced packets:** A single `recv()` may return fewer bytes than requested or span multiple packets; framing must strictly read exact header + payload byte counts.
- **Large prefill payloads:** Prefill tensors like `(1, 2048, 8192)` in `bf16` with residual are ~64 MB; ensure buffer handling avoids unnecessary memory copies and does not deadlock on TCP send/recv buffers.

## Acceptance Criteria

1. Header pack/unpack strictly matches the 27-byte little-endian layout (`magic=0x4E503031`, all fields at exact offsets).
2. Unit tests verify bit-exact roundtrip transfer over `127.0.0.1` for shapes `(1, 1, 8192)` and `(1, 2048, 8192)` (plus 2D `(seq_len, hidden_dim)`), across `float16`, `bfloat16`, and `float32`, both with and without `residual`.
3. Unit tests verify `Clear KV Cache` (`0x02`) and `Ping` (`0x03`) control packets, malformed `magic` rejection, and `req_id` mismatch handling.
4. A loopback latency benchmark/test logs roundtrip latency for `(1, 1, 8192)` decode-sized packets and `(1, 2048, 8192)` prefill-sized packets.
5. All tests pass via `.venv/bin/python -m pytest` and pass `pre-commit` / linting checks.
