# Sprint Report: FEAT-003

- **Assignee:** claude
- **Base Branch:** main
- **Work Branch:** feat/FEAT-003-vllm-np-cli-layer-partitioning
- **Completed At:** 2026-12-06T03:43:00+07:00

## Summary of Changes

- `vllm/config/network_parallel.py` (new): `NetworkParallelConfig` with `np_enable`, `np_local_layers` (`"start:end"`), `next_device`, `host_device`.
    - Field validation runs only when `np_enable=True`: `np_local_layers` must be `0:end` with `end > 0`, and both addresses must be `host:port` (IPv6 `[::1]:port` is accepted) with a port in 1-65535.
    - `verify_with_vllm_config()` requires `end < num_hidden_layers`. It also sets `enforce_eager=True`, which disables CUDA graphs and torch.compile, and `max_num_seqs=1`, logging a warning for each. This is platform-agnostic, so a plugin platform such as `vllm-metal` is not rejected.
    - `get_np_local_layers(n)`: returns this host's slice when NP is enabled and `n` equals the served model's layer count. Otherwise it returns `None`.
- `vllm/config/parallel.py`: `ParallelConfig.network_parallel_config` is a nested field, following the same pattern as `fault_tolerance_config`.
- `vllm/config/vllm.py`: one line in `__post_init__` calls `verify_with_vllm_config`. It returns immediately when NP is disabled.
- `vllm/distributed/utils.py`: `get_pp_indices` splits only `[np_start, np_end)` across the local PP ranks. Because the change is here, every user of `get_pp_indices` picks up the NP slice: `make_layers`, the Transformers backend `_pp_indices`, `ModelConfig.get_layers_start_end_indices` and `pp_splits_layer_sharing`. No model files changed.
    - Remote layers become `PPMissingLayer`, so `AutoWeightsLoader` skips their weights and no KV cache is allocated for them, because KV cache only covers attention layers that were actually built.
    - `VLLM_PP_LAYER_PARTITION` must now sum to `np_end - np_start`.
- `vllm/engine/arg_utils.py`: the four `EngineArgs` fields mirror the config defaults. A new `NetworkParallelConfig` CLI group adds `--np-enable/--no-np-enable`, `--np-local-layers`, `--next-device` and `--host-device`.

## Verification

- `PYTHONPATH=<worktree> VLLM_TARGET_DEVICE=cpu .venv/bin/python -m pytest tests/distributed/test_pipeline_partition.py`: 21 passed.
    - NP disabled: PP=1 gives `[0,80)`. PP=2 gives `[0,40)` and `[40,80)`.
    - NP `0:40`: PP=1 gives `[0,40)`. PP=2 gives `[0,20)` and `[20,40)`.
    - Custom partition `10,30` with NP gives `[0,10)` and `[10,40)`. A partition summing to the full model (`40,40`) is rejected.
    - A layer stack of a different depth is not sliced.
    - `make_layers` plus `AutoWeightsLoader`: only layers 0-39 have parameters and load weights, and nothing is reported for layers 40-79.
- `tests/engine/test_arg_utils.py`: 133 passed, 1 failed. The failure is `test_multi_node_world_size_includes_pcp`, and it fails on `main` too: the macOS CPU runner has no Triton, so PCP is unsupported.
    - New tests cover 10 invalid flag combinations.
    - The CLI-to-engine-config test checks that eager mode is forced, `cudagraph_mode=NONE`, `max_num_seqs=1`, and that an out-of-range `0:12` on opt-125m is rejected.
- `vllm serve --help=NetworkParallelConfig` shows all four flags with their help text and defaults.
- `pre-commit run`: every hook passes except `check-filenames`. It flags `Network Parallelism Architecture.pdf`, which has spaces in its name and comes from the earlier `add plan` commit.

## Notes / Breaking Changes

- FEAT-004 should read the config from `vllm_config.parallel_config.network_parallel_config` and get the parsed `(start, end)` from its `local_layers` property.
- Not done:
    - **Skipping safetensors shards that hold only remote layers.** `is_unused_checkpoint_weight` is model-specific and PP has no generic rule for it. This can be added later if load time matters.
    - **Telling the backbone apart from draft or auxiliary layer stacks.** This is done by comparing layer counts, so a draft model with exactly the same depth as the target would also be sliced.
    - **Rust frontend.** Not touched, because these are engine-only args.
- `ParallelConfig.compile_factors` now includes `np_enable` and `np_local_layers`. This changes the compile-cache hash once for everyone.
