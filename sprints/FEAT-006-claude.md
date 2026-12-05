# Sprint Report: FEAT-006

- **Assignee:** claude
- **Base Branch:** main
- **Work Branch:** feat/FEAT-006-np-vllm-metal-mlx-mac-support
- **Completed At:** 2026-12-06T04:13:17+07:00 (Parts 1 and 3; Part 2 blocked)

## Summary of Changes

- `np_worker/mlx_backend.py`: new `--backend mlx` (`MlxBackend`) running Llama,
  Qwen2, and Qwen3 layer slices in MLX unified memory, using `mx.fast` RMSNorm,
  RoPE, and SDPA. It keeps the vLLM `(hidden_states, residual)` contract,
  converts `bfloat16` bit-exactly through int16 views, and uses a per-request
  KV cache that supports chunked prefill, decode, and replay. MLX evaluates
  outputs and the cache before serialization.
- It loads only the shards and tensors of `[start, end)` through `mx.load`. It
  supports `mlx_lm` 4-bit and 8-bit checkpoints through the `quantization`
  config, including per-module overrides. `Clear KV Cache` also calls
  `mx.clear_cache()`.
- `np_worker/__main__.py`: lazily imports `mlx`, adds `--backend mlx` and
  `--mlx-cache-limit-gb`. When MLX is missing, the worker exits with code 1
  and an install hint instead of a traceback.
- `np_worker/backend.py`: new `LayerBackend` base class holds packet
  validation and per-request cache bookkeeping, shared by `TorchBackend` and
  `MlxBackend`.
- `np_worker/model_shard.py`: config validation and shard grouping are now
  shared helpers (`load_config`, `shard_files`). The torch backend also rejects
  MLX-quantized checkpoints.
- `benchmarks/benchmark_np_worker_backends.py`: compares prefill and decode
  latency and memory across backends.
- `docs/features/network_parallel_worker.md`: new MLX section.

## Verification

All checks ran on Apple M4 with MLX 0.32.5 and PyTorch 2.15.

- `.venv/bin/python -m pytest -q --confcutdir=tests/np_worker tests/np_worker tests/distributed/test_np_core.py`:
  58 passed. This includes the MLX tests: split parity against the unsplit HF
  reference for Llama, Qwen2, and Qwen3 over prefill, chunked prefill, and
  decode; float16 and bfloat16 parity against `TorchBackend`; bit-exact
  bfloat16 round trip; selective shard loading; 4-bit and 8-bit quantized
  loading; and Ping, Forward, and Clear over TCP with `serve`.
- With `mlx` blocked (simulated Linux CI), `tests/np_worker` reported 8
  passed and 1 skipped. `test_mlx_backend.py` is skipped through
  `pytest.importorskip`.
- CLI smoke test: `python -m np_worker --backend mlx --mlx-cache-limit-gb 2`
  answered Ping, prefill, decode, and Clear over localhost.
- Benchmark on a synthetic 8-layer bf16 Qwen3 (hidden 1024, 512-token prompt):
  torch MPS took 62.6 ms for prefill and 5.5 ms per decode step; MLX took
  47.5 ms and 4.3 ms.
- `pre-commit run --files <changed>` passed with `check-filenames` skipped.
  That hook fails on the base branch's `Network Parallelism Architecture.pdf`.

## Notes / Breaking Changes

- **Part 2 (`vllm-metal` bridge) is blocked on FEAT-004.** `NPManager` and
  `NetworkParallelStage` do not exist on any branch yet, so the hook contract,
  `metal_adapter.py`, and acceptance criterion 4 are not implemented. The
  FEAT-003 `NetworkParallelConfig` only forces eager mode and has no CUDA-only
  check, so it does not reject `MetalPlatform`.
- No real checkpoint was available locally, so parity was only checked on tiny
  random models.
- `vllm-metal` paged-attention kernels are not used. The backend always uses
  `mx.fast.scaled_dot_product_attention`.
- The branch merges `feat/FEAT-002-np-standalone-worker`, which includes
  FEAT-001, so it can run on its own. Refactoring FEAT-002's
  `backend.py`/`model_shard.py` may conflict with later FEAT-002 edits.
