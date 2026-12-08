# Sprint Report: FEAT-001

- **Assignee:** agy
- **Base Branch:** main
- **Work Branch:** feat/FEAT-001-np-wire-protocol-transport
- **Completed At:** 2026-12-06T03:35:00+07:00

## Summary of Changes

- Added standalone `np_core` package with zero dependency on `vllm`, CUDA, Triton, NCCL, or NumPy (Python stdlib + `torch` only):
    - `np_core/protocol.py`: 27-byte little-endian binary header (`<IBQIBIIB`, `magic=0x4E503031`), `OpCode` (`FORWARD=0x01`, `CLEAR_KV=0x02`, `PING=0x03`), `DTypeCode` (`fp16=0`, `bf16=1`, `fp32=2`), deterministic BLAKE2b `uint64` `hash_req_id`, zero-copy byte-view serialization (`tensor_as_memoryview`, `tensor_to_bytes`, `prepare_forward_buffers`, `serialize_forward_packet`), and `torch.frombuffer` deserialization (`deserialize_tensors`) supporting bit-exact `float16`/`bfloat16`/`float32`, 2D `(seq_len, hidden_dim)` and 3D `(1, seq_len, hidden_dim)` shapes, optional send/recv dtype conversion hooks, and strict header/payload validation (`ProtocolError`, `ReqIdMismatchError`).
    - `np_core/transport.py`: persistent raw TCP transport (`NPTransport`) with `TCP_NODELAY=1`, configurable 4 MiB `SO_SNDBUF`/`SO_RCVBUF` (gracefully handling OS caps), `SO_REUSEADDR=1`, scatter-gather `sendmsg` (with `sendall` fallback), exact byte-count framing (`recv_into`), `selectors`-based multi-connection listener supporting both the Loopback Proxy Pattern and multi-hop chaining, lazy connect with automatic reconnect, timeouts (`TransportTimeoutError`), and high-level `send_tensor`, `recv_tensor`, `send_clear_kv`, `ping`, `reply_ping`, `send_packet`, `recv_packet`, and context-manager `close()`.
    - `np_core/__init__.py`: public package exports.
- Added comprehensive unit test suite and loopback latency benchmark in `tests/distributed/test_np_core.py` (38 tests covering zero-vLLM import check, exact 27-byte header offsets, deterministic `req_id` hashing, malformed packet rejection, bit-exact roundtrip across `(1, 1, 8192)`, `(1, 2048, 8192)`, `(1, 8192)`, `(16, 4096)` x `fp16`/`bf16`/`fp32` x with/without residual, dtype conversion hooks, `Clear KV Cache` / `Ping`, `req_id` mismatch, fragmented/coalesced TCP framing, 3-node multi-hop loopback chain, peer-restart reconnect, timeouts, and latency logging).
- Tethered `tests/distributed/test_np_core.py` and `np_core` dependency in `.buildkite/test_areas/distributed.yaml`.

## Verification

- `PYTHONPATH=. .venv/bin/python -m pytest --noconftest -v -s --log-cli-level=INFO tests/distributed/test_np_core.py`: **38 passed**
    - Loopback decode `(1, 1, 8192)` `bf16` + residual (32 KiB): min `0.067 ms`, median `0.077 ms`, max `0.147 ms`
    - Loopback prefill `(1, 2048, 8192)` `bf16` + residual (64.0 MiB): median `16.090 ms` (`7.77 GiB/s` effective bidirectional)
- `.venv/bin/ruff check np_core tests/distributed/test_np_core.py`: passed
- `.venv/bin/ruff format --check np_core tests/distributed/test_np_core.py`: passed
- `.venv/bin/mypy --config-file /dev/null --python-version 3.11 --ignore-missing-imports --check-untyped-defs np_core tests/distributed/test_np_core.py`: passed (0 issues)
- Local vLLM pre-commit checks (`check_spdx_header.py`, `check_forbidden_strings.py`, `check_docstring_style.py`, `check_boolean_context_manager.py`, `check_test_tethering.py`, `check_buildkite_step_keys.py`): all passed

## Notes / Breaking Changes

- None. Zero vLLM core files were modified.
- `np_core` is placed at top-level `np_core/` so both vLLM Host (`FEAT-004`) and standalone remote workers (`FEAT-002`, `FEAT-006`) can import it without triggering `vllm` top-level imports.
- `NPTransport.recv_packet()` returns `(PacketHeader, bytearray)` and `NPTransport.send_packet(header, payload)` accepts raw buffer(s), allowing `FEAT-006` (MLX backend) to bridge `mx.array` bytes directly without PyTorch overhead.
