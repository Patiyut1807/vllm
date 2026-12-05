<!--
TASK_ID: FEAT-006
STATUS: BLOCKED
SPEC_VERSION: 1
ASSIGNEE: claude
BASE_BRANCH: main
WORK_BRANCH: feat/FEAT-006-np-vllm-metal-mlx-mac-support
SPRINT_REPORT: sprints/FEAT-006-claude.md
UPDATED_AT: 2026-12-06T04:13:17+07:00
HANDOFF_NOTE: Parts 1 and 3 (MLX backend, optional deps, benchmark) are done on WORK_BRANCH. Part 2 (vllm-metal NPManager hooks, metal_adapter, AC4) waits for FEAT-004 NPManager/NetworkParallelStage.
-->

# FEAT-006: Apple Silicon `vllm-metal` & MLX Backend Support for Mac

## Overview
Add first-class Apple Silicon acceleration for Network Parallelism (NP) using **MLX** and **`vllm-metal`** (`vllm-project/vllm-metal`) so MacBook Pro M-series devices (e.g., MacBook Pro M4 24GB Unified Memory) are not limited to slower PyTorch MPS execution. This covers:
1. A fast **`--backend mlx`** execution backend in `np_worker` (native Metal/MLX compute, unified memory, native `bfloat16`, and quantized 4-bit/8-bit weights for 70B+ models).
2. A clean **`vllm-metal` plugin compatibility bridge** so a Mac running `vllm-metal` (`MetalPlatform` / `MetalWorker` / `MetalModelRunner`) can participate in an NP cluster either as a high-speed **Worker** or as a **Host** (e.g., PC+Mac, Mac+Mac, or Mac+PC).

## Dependencies
- `FEAT-001` (`np_core` binary wire protocol & TCP transport).
- `FEAT-002` (`np_worker` pluggable `WorkerBackend` interface).
- `FEAT-004` (platform-agnostic `NPManager` & `NetworkParallelStage` hooks — required for Part 2 `vllm-metal` Host compatibility).

## Requirements

### 1. MLX Worker Backend (`np_worker` `--backend mlx`)
Implement the `WorkerBackend` interface from `FEAT-002` using Apple's `mlx` (and optionally `mlx_lm` / `vllm-metal` Metal attention kernels when installed):
- **Wire Protocol Compatibility (`NP01`):**
  - Convert incoming `np_core` raw byte payloads (`fp16`, `bf16`, `fp32`) directly to/from `mx.array` with minimal copies and bit-exact `bfloat16` preservation (no intermediate fp32 upcast unless explicitly requested).
  - Preserve the exact vLLM `(hidden_states, residual)` fused-add-RMSNorm contract across `[start_layer, end_layer)` so the MLX worker is 100% drop-in wire-compatible with a CUDA vLLM Host.
- **Partial Safetensors & Quantized Shard Loading:**
  - Read `config.json` and `model.safetensors.index.json` (or single `model.safetensors`) and load **only** `model.layers.{i}.*` for `start_layer <= i < end_layer` directly into MLX Unified Memory (`mx.load` / selective shard loading).
  - Support Llama (`LlamaForCausalLM`) and Qwen2/Qwen3 (`Qwen2ForCausalLM`, `Qwen3ForCausalLM`) layers.
  - Support MLX/safetensors quantized checkpoints (e.g., 4-bit / 8-bit group-quantized weights when present in `config.json` / `quantization`) so a 24GB Mac M4 can comfortably hold ~45% of a 70B+ model alongside KV cache.
- **MLX Unified-Memory KV Cache:**
  - Keyed by `req_id` (`uint64`), supporting prefill (`seq_len > 1`, including chunked prefill `seq_pos > 0`), decode (`seq_len == 1`), and immediate release on `op_code=0x02` (`Clear KV Cache`) including `mx.clear_cache()` / memory reclamation.
- **CLI Integration:**
  ```bash
  python np_worker.py \
    --model /path/to/model \
    --backend mlx \
    --np-local-layers 40:80 \
    --listen 0.0.0.0:29500 \
    --host-device 192.168.1.10:29501
  ```
  - Auto-select `mlx` or warn cleanly when `--backend mlx` is requested on non-Apple-Silicon hardware (missing `mlx` package must fail with a clear, actionable installation message rather than a raw `ImportError` traceback).

### 2. `vllm-metal` Platform Plugin Compatibility Bridge
Because `vllm-metal` is an external hardware plugin for vLLM (`MetalPlatform`, `MetalWorker`, `MetalModelRunner`), ensure upstream vLLM's NP implementation integrates cleanly with it without breaking non-Metal installs:
- **Runner / Worker Hook Contract:**
  - Expose a clean, documented integration surface on `NPManager` (e.g., `bind_forward_context(req_ids, is_dummy_run)` and `on_requests_finished(finished_req_ids)`) and verify `vllm/v1/worker/worker_base.py` / `vllm/distributed/network_parallel/` requires zero CUDA calls when `current_platform` is not CUDA (e.g., `MetalPlatform` or CPU).
  - Provide an optional adapter/helper module (e.g., `vllm/distributed/network_parallel/metal_adapter.py`) or `vllm-metal` integration patch/guide showing how `MetalModelRunner` invokes `NPManager` and `NetworkParallelStage` (bridging MLX arrays <-> `np_core` bytes without PyTorch MPS overhead when `vllm-metal` runs as Host).
- **Safe `vllm-metal` Defaults:**
  - Ensure `NetworkParallelConfig` validation in `FEAT-003` does not reject `MetalPlatform` (e.g., CUDA-graph checks must check platform capability cleanly instead of assuming NVIDIA CUDA).
  - Support `vllm-metal` Metal paged-attention / custom kernels when available in the worker environment, with graceful fallback to pure `mlx.core.fast.scaled_dot_product_attention`.

### 3. Optional Dependency Isolation
- `mlx`, `mlx_lm`, and `vllm_metal` MUST remain strictly optional dependencies (lazy-imported only when `--backend mlx` or `vllm-metal` is actively used) so Linux CUDA hosts and CI environments are completely unaffected.

## Edge Cases & Constraints
- **MLX Lazy Evaluation:** MLX operations are lazily evaluated (`mx.eval` required before reading output bytes to send over TCP); ensure explicit `mx.eval(out_h, out_r)` before serialization so latency timing is accurate and computation completes cleanly.
- **Unified Memory Pressure on 24GB Mac:** On a 24GB Mac M4, OS + WindowServer share unified memory; ensure `Clear KV Cache` (`0x02`) drops references and reclaims MLX buffer cache (`mx.clear_cache()`), and optionally expose `--mlx-cache-limit-gb` to cap MLX allocator cache and prevent macOS memory-pressure kills.
- **Exact `bfloat16` Roundtrip:** Unlike older PyTorch MPS, Apple Silicon MLX supports `mx.bfloat16` natively on M2/M3/M4; verify raw 16-bit payload bytes map cleanly between `torch.bfloat16` (CUDA Host) and `mx.bfloat16` (Mac MLX Worker).
- **Non-Mac CI Compatibility:** Unit tests for protocol bridging, config parsing, and plugin hooks must run on Linux/CPU CI (mocking or skipping MLX execution tests cleanly with `pytest.importorskip("mlx")` when `mlx` is absent).

## Acceptance Criteria
1. `np_worker.py --backend mlx` loads only `[start_layer, end_layer)` from sharded safetensors into MLX and passes `Ping` (`0x03`), `Forward` (`0x01`), and `Clear KV Cache` (`0x02`).
2. On Apple Silicon (when `mlx` is installed): numerical parity test confirms `--backend mlx` matches the unsplit reference model (and `--backend torch` output) on Llama and Qwen2/Qwen3 models across prefill + multi-step decode in `float16` and `bfloat16`.
3. Quantized checkpoint test verifies partial-layer loading and forward pass with an MLX-quantized (4-bit/8-bit) shard on Apple Silicon.
4. Platform-agnostic unit test confirms `NPManager`, `NetworkParallelStage`, and `NetworkParallelConfig` operate without CUDA dependencies when simulating a non-CUDA platform (such as `vllm-metal`'s `MetalPlatform`).
5. Benchmark utility compares decode/prefill latency and memory footprint between `--backend torch` (MPS) and `--backend mlx` on Mac, and all tests / `pre-commit` checks pass cleanly.
