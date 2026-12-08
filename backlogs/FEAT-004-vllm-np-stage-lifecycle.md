<!--
TASK_ID: FEAT-004
STATUS: DONE
SPEC_VERSION: 2
ASSIGNEE: agy
BASE_BRANCH: main
WORK_BRANCH: feat/FEAT-004-vllm-np-stage-lifecycle
SPRINT_REPORT: sprints/FEAT-004-agy.md
UPDATED_AT: 2026-12-06T04:20:30+07:00
HANDOFF_NOTE: none
-->

# FEAT-004: vLLM Host `NetworkParallelStage`, Model Hook & KV Cache Lifecycle

## Overview

Implement the Host-side Loopback Proxy execution path in vLLM: inject `NetworkParallelStage(nn.Module)` after the Host's final local transformer layer (before final `RMSNorm` and `LM Head`), stream `(hidden_states, residual)` over TCP to `--next-device` and receive the processed activations back on `--host-device`, and propagate request lifecycle events (`Clear KV Cache` on finish/abort/preemption) to remote workers.

## Dependencies

- `FEAT-001` (`np_core` wire protocol & TCP transport).
- `FEAT-003` (vLLM NP config, CLI flags & Host layer partitioning).

## Requirements

### 1. `NetworkParallelStage(nn.Module)`

Create an encapsulated NP runtime module (e.g., `vllm/distributed/network_parallel/stage.py`) implementing `NetworkParallelStage`:

- Holds/manages the `NPTransport` connection (`next_device`, `listen_addr=host_device`) and performs an optional startup health check (`Ping`) with clear error reporting if the remote worker is unreachable.
- `forward(hidden_states, residual, positions) -> tuple[torch.Tensor, torch.Tensor | None]`:
    - Preserves original `device` and `dtype` of `hidden_states`.
    - Reads the active request context (`req_id`, dummy-run flag) provided by the runner.
    - **Dummy / Profiling Bypass:** During vLLM memory profiling or dummy forward passes (no active real request), MUST bypass TCP I/O and return `(hidden_states, residual)` directly so GPU memory profiling completes without stalling or polluting the Worker.
    - **Tensor Transfer:** Detaches and moves `hidden_states` (and `residual` if not `None`) to contiguous CPU tensors, extracts `start_pos = int(positions[0].item())`, sends via `transport.send_tensor(req_id, seq_pos, hidden_states, residual)`, receives `(out_h_cpu, out_r_cpu)` via `transport.recv_tensor(req_id)`, and moves both back to `(device, dtype)`.
    - **TP > 1 Coordination on Host:** When Host uses Tensor Parallelism (`tp_world_size > 1`), only TP rank 0 performs TCP send/recv; TP rank 0 broadcasts `(out_h, out_r)` to other TP ranks via the TP process group so the remote Worker receives each step exactly once.
    - **PP > 1 Coordination on Host:** Only `get_pp_group().is_last_rank` activates `NetworkParallelStage` (after its local layers and immediately before final `RMSNorm` + `LM Head`). Earlier PP ranks pass intermediate tensors via standard vLLM PP.

### 2. Model Execution Hook

- Integrate `NetworkParallelStage` cleanly into target decoder-only models (`LlamaModel` in `vllm/model_executor/models/llama.py`, `Qwen3Model` in `vllm/model_executor/models/qwen3.py`, and `TransformersForCausalLM` / Qwen2 path if applicable) right after the local layers loop on `get_pp_group().is_last_rank` when NP is enabled, immediately before `self.norm(hidden_states, residual)`.
- Keep per-model changes minimal (ideally a 2–4 line call to a shared helper/module, with zero overhead when NP is disabled).
- Ensure `NetworkParallelStage` is not registered with trainable parameters that would confuse `AutoWeightsLoader` or weight sharding.

### 3. Request ID Propagation & KV Cache Lifecycle

- **Active `req_id` propagation:** Because vLLM model `forward()` methods do not accept `req_id` as a parameter, pass the active request's hashed `req_id` (and dummy-run indicator) from the runner into `ForwardContext.additional_kwargs` (or a lightweight encapsulated NP execution context).
    - Validate single-request invariant (`num_reqs == 1` for PoC): if more than 1 concurrent request arrives in a batch while NP is active, raise a clear runtime error rather than silently corrupting KV cache state.
- **KV Cache Cleanup (`op_code = 0x02`):**
    - Hook into request completion / abort / preemption (`finish_requests` in `vllm/v1/worker/gpu/model_runner.py`, keeping the core file edit to a single minimal delegation call like `if self.np_manager is not None: self.np_manager.on_requests_finished(finished_req_ids)`).
    - Only the owning rank (`is_last_rank` and `tp_rank == 0`) sends `Clear KV Cache` (`0x02`) packets for each finished/aborted/preempted `req_id` to `--next-device` so the remote Worker frees RAM/MPS memory immediately.
- **Graceful Shutdown:** Close TCP sockets cleanly when the worker/engine shuts down.

## Edge Cases & Constraints

- **Core Files Policy (`AGENTS.md`):** `vllm/v1/worker/gpu/model_runner.py` is a most-critical core file. Keep all NP logic encapsulated in the dedicated NP package; changes to `model_runner.py` must be strictly minimal (guarded by `if self.np_manager is not None`), adding zero CPU/GPU sync and zero overhead on the default non-NP path.
- **Platform-Agnostic Host Interface (`vllm-metal` readiness):** Do NOT hardcode CUDA-only APIs (e.g., `.cuda()`, raw NCCL) inside `NetworkParallelStage` or `NPManager`. Use `hidden_states.device` and vLLM's distributed abstractions, and expose `NPManager`'s step/finish hooks cleanly (e.g., reusable by external platform plugins such as `vllm-metal`'s `MetalModelRunner` in `FEAT-006`).
- **Residual Pair Guarantee:** Always send AND receive both `(hidden_states, residual)` together; dropping `residual` will break final `RMSNorm` and produce garbled output.
- **Chunked Prefill & Continuous Decode:** `start_pos` must accurately reflect the first token's position in the current forward pass (`int(positions[0].item())`), supporting both initial prefill (`seq_pos = 0, seq_len > 1`), chunked prefill (`seq_pos > 0, seq_len > 1`), and decode (`seq_pos > 0, seq_len == 1`).
- **Preempted / Aborted Requests:** Ensure aborted client connections and preempted requests also trigger `Clear KV Cache` (`0x02`) so remote memory never leaks.

## Acceptance Criteria

1. Unit test with a mock TCP worker verifies `NetworkParallelStage.forward()` sends `(hidden_states, residual)` with correct `req_id` and `seq_pos`, receives modified tensors back, and restores original `(device, dtype)`.
2. Unit test verifies dummy/profiling forward passes bypass TCP I/O completely.
3. Unit test verifies TP rank coordination (only TP rank 0 performs socket I/O; non-zero TP ranks receive broadcast outputs).
4. Integration test with a tiny `LlamaModel` (split locally with mock TCP loopback worker) confirms `NetworkParallelStage` runs between local layers and final `RMSNorm` + `LM Head`, producing exact expected logits.
5. Unit test verifies `on_requests_finished` dispatches `op_code=0x02` (`Clear KV Cache`) with the matching hashed `req_id` for finished, aborted, and preempted requests.
6. Diff against core files (`model_runner.py`, `llama.py`, etc.) is minimal, clean, adds zero overhead when NP is disabled, and passes `pre-commit` / `pytest`.
