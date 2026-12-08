# Sprint Report: FEAT-004

- **Assignee:** agy
- **Base Branch:** main
- **Work Branch:** feat/FEAT-004-vllm-np-stage-lifecycle
- **Completed At:** 2026-12-06T04:20:30+07:00

## Summary of Changes

- `vllm/distributed/network_parallel/` (new encapsulated, platform-agnostic NP host runtime package):
    - `context.py`: `NPForwardContext`, `NP_FORWARD_CONTEXT_KEY`, `NPContextBinding`, `get_np_forward_context`, and `set_np_forward_context` — propagates hashed `req_id` and `is_dummy_run` through `ForwardContext.additional_kwargs` with a standalone context manager fallback for external platform plugins (e.g., `vllm-metal` in `FEAT-006`).
    - `manager.py`: `NPManager`, `maybe_build_np_manager`, `get_np_manager`, `set_np_manager`, `ensure_np_shutdown`, and `resolve_np_rank_roles` — owns the persistent `NPTransport` on the I/O rank (`is_last_pp_rank` and `tp_rank == 0`), supports optional startup `Ping` (`0x03`) health checks, enforces the single-request invariant (`num_reqs <= 1`) on real runs, dispatches deduplicated `Clear KV Cache` (`0x02`) packets for finished/aborted/preempted requests, and closes sockets cleanly on `shutdown()`.
    - `stage.py`: parameter-free `NetworkParallelStage(nn.Module)` and `maybe_build_np_stage` — bypasses TCP I/O on non-last PP ranks and during dummy/profiling passes, streams `(hidden_states, residual)` with `start_pos` over TCP on TP rank 0 (sharing `NPManager`'s persistent transport when active), validates the residual-pair contract, restores original `(device, dtype, ndim)`, and broadcasts `(out_h, out_r)` across TP ranks when `tp_world_size > 1` using platform-agnostic `GroupCoordinator.broadcast`.
- Model execution hooks (minimal, zero overhead when NP is disabled):
    - `vllm/model_executor/models/llama.py` (`LlamaModel`): +5 lines (`self.np_stage` created via `maybe_build_np_stage` and invoked right after local layers before `self.norm`).
    - `vllm/model_executor/models/qwen3.py` (`Qwen3Model`): +5 lines (same pattern).
    - `vllm/model_executor/models/transformers/base.py` (`Base`, serving `TransformersForCausalLM` / `LlamaForCausalLM` / `Qwen2ForCausalLM`): enables `pipeline_parallel()` layer slicing when NP is active with `PP=1`, attaches a forward hook on `layers[end_layer - 1]`, and folds returned remote `residual` into `hidden_states` before HF's final `norm`.
- Runner lifecycle hooks (minimal, `np_manager is not None`-guarded):
    - `vllm/v1/worker/gpu/model_runner.py` (`GPUModelRunner`): +8 lines across `__init__`, `finish_requests`, `execute_model`, and `shutdown`.
    - `vllm/v1/worker/cpu/standalone_model_runner.py` (`StandaloneCPUModelRunner`): +8 lines mirroring `GPUModelRunner` for CPU/macOS parity.
- Tests & CI wiring:
    - `tests/distributed/test_network_parallel_stage.py`: 21 unit and integration tests covering TCP roundtrips across `fp16`/`bf16`/`fp32` and prefill/chunked-prefill/decode, residual-drop protection, dummy/profiling bypass, TP rank-0 I/O + broadcast coordination, non-last PP no-op, startup `Ping` health check, single-request invariant, `ForwardContext.additional_kwargs` + standalone binding, `Clear KV Cache` (`0x02`) dispatch on finished/aborted/preempted requests via `GPUModelRunner.finish_requests` and `StandaloneCPUModelRunner.finish_requests`, split 4-layer `LlamaModel` and `Qwen3Model` bit-exact logit parity with `AutoWeightsLoader` verification, and `TransformersForCausalLM` residual folding.
    - `.buildkite/test_areas/distributed.yaml`: wired `test_network_parallel_stage.py` into Buildkite distributed tests.

## Verification

- `PYTHONPATH=/Users/10dev/Documents/github/wt-FEAT-004-agy VLLM_TARGET_DEVICE=cpu .venv/bin/python -m pytest -v tests/distributed/test_network_parallel_stage.py tests/distributed/test_np_core.py tests/distributed/test_pipeline_partition.py`: **80 passed** (21 new stage/lifecycle tests + 38 `np_core` tests + 21 partition tests).
- Final re-run after formatting & dead-code cleanup: `pytest -v tests/distributed/test_network_parallel_stage.py`: **21 passed** in 17.51s.
- `SKIP=check-filenames .venv/bin/pre-commit run --files ...`: **all hooks passed** (`ruff check`, `ruff format`, `typos`, `mypy`, `check-test-tethering`, `check-spdx`, `check-dead-code`, `check-auto-label`). (`check-filenames` only flags the pre-existing `Network Parallelism Architecture.pdf` from `main`.)

## Notes / Breaking Changes

- Merged dependency branches `feat/FEAT-001-np-wire-protocol-transport` and `feat/FEAT-003-vllm-np-cli-layer-partitioning` into this work branch so the branch is self-contained and testable before those PRs merge into `main`.
- `NPManager` exposes a platform-agnostic, CUDA-free integration surface (`bind_forward_context(req_ids, is_dummy_run)` usable both inside `set_forward_context` and as a standalone context manager, `on_requests_finished(finished_req_ids)`, `check_health()`, and `shutdown()`) ready for `vllm-metal`'s `MetalModelRunner` in `FEAT-006`.
