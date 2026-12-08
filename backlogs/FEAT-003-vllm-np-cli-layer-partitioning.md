<!--
TASK_ID: FEAT-003
STATUS: DONE
SPEC_VERSION: 2
ASSIGNEE: claude
BASE_BRANCH: main
WORK_BRANCH: feat/FEAT-003-vllm-np-cli-layer-partitioning
SPRINT_REPORT: sprints/FEAT-003-claude.md
UPDATED_AT: 2026-12-06T03:43:00+07:00
HANDOFF_NOTE: none
-->

# FEAT-003: vLLM Network Parallelism Config, CLI Flags & Host Layer Partitioning

## Overview

Add Network Parallelism (NP) configuration and CLI arguments to vLLM, and extend vLLM's layer construction (`make_layers`) and weight loading so that the Host only instantiates, loads weights for, and allocates KV cache for its assigned `--np-local-layers` slice — even when combined with local Pipeline Parallelism (`--pipeline-parallel-size`) or Tensor Parallelism (`--tensor-parallel-size`).

## Dependencies

- None (can be developed in parallel with `FEAT-001` and `FEAT-002`; `FEAT-004` depends on this).

## Requirements

### 1. Configuration & CLI Arguments

Follow vLLM's CLI conventions (see `.agents/skills/add-cli-arg/SKILL.md` and `AGENTS.md`):

- Define a dedicated config structure (e.g., `NetworkParallelConfig` or fields on `ParallelConfig` exposed via `EngineArgs` in `vllm/engine/arg_utils.py`) supporting these CLI flags on `vllm serve` and `python -m vllm.entrypoints.openai.api_server`:
    - `--np-enable`: boolean flag (default `False`) enabling Network Parallelism.
    - `--np-local-layers`: string slice `"start:end"` (e.g., `"0:40"`), specifying the half-open `[start, end)` transformer layers hosted locally on the PC.
    - `--next-device`: string `"host:port"` pointing to the first remote Worker (e.g., `"192.168.1.50:29500"`).
    - `--host-device`: string `"host:port"` where the Host listens for activations returning from the final remote Worker (e.g., `"192.168.1.10:29501"`).
- Config validation:
    - When `--np-enable` is `False`, all NP code paths are completely inactive with zero overhead.
    - When `--np-enable` is `True`:
        - Validate `--np-local-layers` parses as `"start:end"` with `0 <= start < end` (and `end <= num_hidden_layers` once model config is known; for PoC Host holds layer 0, so validate `start == 0` unless explicitly generalized, and `end < num_hidden_layers`).
        - Validate `--next-device` and `--host-device` are provided in valid `host:port` format.
        - Enforce safe execution mode for PoC: prevent CUDA Graph / compiled graph capture of socket I/O (either automatically enforce eager execution / disable cudagraphs when `--np-enable` is set, or raise a clear validation error requiring `--enforce-eager`). Keep validation platform-agnostic so external hardware plugins like `vllm-metal` (`MetalPlatform`) are not rejected.
        - Warn or enforce `--max-num-seqs 1` when unsupported multi-sequence batching is configured for NP PoC (document clearly so users cannot hit silent corruption).
    - Check `rust/AGENTS.md` if frontend CLI args are affected (engine args in `EngineArgs` should follow the standard `EngineArgs` recipe).

### 2. Host Layer Partitioning & VRAM Skipping

Inspect and extend vLLM's existing PP layer mechanism rather than bolting per-model `load_weights` hacks onto every architecture:

- In `vllm/model_executor/models/utils.py`, `make_layers(num_hidden_layers, layer_fn, prefix)` currently partitions `[0, num_hidden_layers)` across `get_pp_group()` ranks and fills non-local slots with `PPMissingLayer()`.
- When NP is active (`np_local_layers = (np_start, np_end)`):
    - Partition **only** the Host's local range `[np_start, np_end)` across the Host's local PP ranks (`get_pp_group().world_size`):
        - Example 1 (`PP=1`, `num_hidden_layers=80`, `--np-local-layers 0:40`): Rank 0 gets `start_layer=0, end_layer=40`; layers `40..79` are `PPMissingLayer()`.
        - Example 2 (`PP=2`, `num_hidden_layers=80`, `--np-local-layers 0:40`): PP Rank 0 gets `0..20`, PP Rank 1 gets `20..40`; layers `40..79` are `PPMissingLayer()` on both ranks.
    - Ensure `AutoWeightsLoader` automatically skips loading weights for all remote layers `[np_end, num_hidden_layers)` (already true for `PPMissingLayer` — verify no missing/unexpected key errors occur on `LlamaForCausalLM` and `Qwen3ForCausalLM` / `TransformersForCausalLM`).
    - Verify Host KV cache allocation only creates attention KV cache layers for the locally instantiated layers `[start_layer, end_layer)`, saving both weight VRAM and KV cache VRAM for remote layers.
    - Where supported by `default_loader.py` (`is_unused_weight` / `filter_safetensors_files_by_weight_name`), avoid even reading safetensors shard files that contain exclusively remote layers.

### 3. Minimal Core Footprint

- Follow `AGENTS.md` design principles: encapsulate NP config/partitioning helpers cleanly in a dedicated module (e.g., `vllm/distributed/network_parallel/` or `vllm/config/network_parallel.py`) and keep edits to existing vLLM files minimal and clean.

## Edge Cases & Constraints

- **Interaction with `VLLM_PP_LAYER_PARTITION`:** If a user sets custom PP partitions alongside `--np-local-layers`, validate that `sum(partitions)` equals the Host's local layer count (`np_end - np_start`), not `num_hidden_layers`.
- **Tied word embeddings (`tie_word_embeddings=True`):** Host owns both `embed_tokens` (on PP first rank) and `lm_head` + final `RMSNorm` (on PP last rank); ensure weight tying still works cleanly with NP enabled under both `PP=1` and `PP=2`.
- **Models with non-standard layer counts / draft models:** Ensure auxiliary/draft models or non-backbone `make_layers` calls aren't accidentally sliced incorrectly if `num_hidden_layers` differs from the main model config.

## Acceptance Criteria

1. `vllm serve --help` and `python -m vllm.entrypoints.openai.api_server --help` display `--np-enable`, `--np-local-layers`, `--next-device`, and `--host-device` with accurate types, defaults, and docstrings.
2. Unit tests verify valid and invalid flag combinations (`--np-enable` without addresses, malformed `start:end`, out-of-range layer indices, CUDA graph / eager guard).
3. Unit tests verify `make_layers` produces the exact expected `(start_layer, end_layer)` and `PPMissingLayer` placements for:
   - NP disabled (unchanged behavior),
   - NP enabled with `PP=1` (`0:40` of 80 layers -> `[0, 40)`),
   - NP enabled with `PP=2` (`0:40` of 80 layers -> rank 0 `[0, 20)`, rank 1 `[20, 40)`).
4. Unit test verifies `AutoWeightsLoader` loads weights for local layers and skips remote `model.layers.{i}.*` weights (`i >= np_end`) without errors or VRAM allocation.
5. `tests/engine/test_arg_utils.py` and new NP unit tests pass via `.venv/bin/python -m pytest`, and `pre-commit` checks pass.
