<!--
TASK_ID: FEAT-002
STATUS: DONE
SPEC_VERSION: 2
ASSIGNEE: codex
BASE_BRANCH: main
WORK_BRANCH: feat/FEAT-002-np-standalone-worker
SPRINT_REPORT: sprints/FEAT-002-codex.md
UPDATED_AT: 2026-12-06T03:39:01+07:00
HANDOFF_NOTE: none
-->

# FEAT-002: Standalone Remote Worker for macOS MPS / CPU (`np_worker`)

## Overview

Build the lightweight standalone Python worker (`np_worker`) that runs on a remote device such as a MacBook Pro (Apple Silicon M4 24GB Unified Memory via PyTorch MPS) or CPU/CUDA. The worker loads **only** its assigned slice of transformer decoder layers (`--np-local-layers start:end`), maintains its own per-request KV cache, runs forward passes on incoming activations over TCP (`np_core`), and forwards results either to the next worker (`--next-device`) or back to the vLLM Host (`--host-device`).

## Dependencies

- `FEAT-001` (`np_core` binary wire protocol & TCP transport).

## Requirements

### 1. Partial Safetensors Weight Loader (`model_shard.py`)

- Read `config.json` from `--model` (local directory or Hugging Face cache path) to determine architecture (`LlamaForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM`), layer count, hidden size, GQA head counts, RoPE parameters, `rms_norm_eps`, and `qk_norm` (for Qwen3).
- Load **only** the weights for layers in `[start_layer, end_layer)`:
    - If `model.safetensors.index.json` exists, inspect `weight_map` and open **only** the `.safetensors` shard files containing `model.layers.{i}.*` where `start_layer <= i < end_layer`.
    - If a single `model.safetensors` exists (no index file), read only the matching tensor keys lazily via `safetensors.safe_open`.
    - **Never** instantiate or load embeddings, `lm_head`, final norm, or layers outside `[start_layer, end_layer)` into RAM/MPS memory.
- Support standard unquantized (`fp16`, `bf16`, `fp32`) checkpoints initially; structure the loader cleanly so quantized checkpoints (e.g., AWQ/GPTQ/FP8/bitsandbytes or safetensors-quantized formats used for 70B+ models) can be plugged in or loaded cleanly.

### 2. vLLM-Compatible Residual Connection & Layer Execution

- **CRITICAL — vLLM Residual Convention:**
  In vLLM's `LlamaDecoderLayer` and `Qwen3DecoderLayer`, each layer takes `(positions, hidden_states, residual)` and returns `(hidden_states, residual)`:
    - `input_layernorm` fuses the residual add: `residual = residual + hidden_states` (or `residual = hidden_states` if `residual is None`), then `hidden_states = rmsnorm(residual)`.
    - After self-attention, `post_attention_layernorm` does `residual = residual + hidden_states`, then `hidden_states = rmsnorm(residual)`.
    - After MLP, the layer returns `(mlp_output, residual)` **without** adding them yet; the next layer's `input_layernorm` (or the Host's final `RMSNorm(hidden_states, residual)`) performs that addition.
- The worker's decoder layers MUST preserve this exact `(hidden_states, residual)` contract from entry (`start_layer`) through exit (`end_layer - 1`) so that the returned `(hidden_states, residual)` feeds seamlessly into the next worker or into vLLM Host's final `RMSNorm` with no accuracy drift.
- Implement RoPE (supporting Llama 3 `rope_scaling` / `rope_theta` and Qwen2/Qwen3 RoPE conventions) using `seq_pos` and `seq_len` from the wire packet.
- Support GQA / MQA attention (`num_key_value_heads != num_attention_heads`), Qwen2 QKV biases (`attention_bias=True`), and Qwen3 Q/K RMSNorm (`q_norm`, `k_norm`).

### 3. Per-Request KV Cache (`kv_cache.py`)

- Maintain KV cache keyed by `req_id` (`uint64`) for local layers `[0 .. num_local_layers - 1]`.
- On Forward (`op_code=0x01`):
    - Prefill (`seq_len > 1`, `seq_pos == 0` or chunked prefill `seq_pos > 0`): write K/V at `[seq_pos : seq_pos + seq_len]` and compute causal attention over `[0 : seq_pos + seq_len]`.
    - Decode (`seq_len == 1`): append/write K/V at `seq_pos` and attend over `[0 : seq_pos + 1]`.
- On Clear KV Cache (`op_code=0x02`):
    - Delete all KV tensors for `req_id` and release device memory (e.g., `torch.mps.empty_cache()` when running on MPS if appropriate).
    - Clearing a non-existent `req_id` must be a safe no-op.

### 4. Standalone Server Loop & CLI (`server.py` / `np_worker.py`)

Expose an executable CLI entrypoint (e.g., `python np_worker.py` or `python -m np_worker`):

```bash
python np_worker.py \
  --model /path/to/model \
  --device mps \
  --np-local-layers 40:80 \
  --listen 0.0.0.0:29500 \
  --host-device 192.168.1.10:29501
```

- CLI flags:
    - `--model`: path to HF model directory.
    - `--backend`: execution backend (`torch` default for PoC; pluggable interface so `FEAT-006` can add `mlx` / `vllm-metal` without modifying `server.py` or `np_core`).
    - `--device`: target compute device (`mps`, `cpu`, `cuda`, or `auto`).
    - `--dtype`: optional compute dtype override (`auto`, `float16`, `bfloat16`, `float32`).
    - `--np-local-layers`: layer slice `start:end` (half-open `[start, end)`).
    - `--listen`: bind address `host:port` to accept incoming packets.
    - `--host-device`: Host loopback return address `host:port` (for the final worker in the chain).
    - `--next-device`: optional next worker address `host:port` (for multi-node chaining with >2 devices; mutually exclusive with `--host-device` as the forward destination).
- Main loop behavior:
    - `0x01` (Forward): deserialize `(hidden_states, residual)` -> move to `--device` -> run `torch.inference_mode()` forward through local layers with `req_id` and `seq_pos` -> move outputs to CPU contiguous -> send to `--next-device` if set, else to `--host-device`.
    - `0x02` (Clear KV Cache): clear local KV cache for `req_id`; if `--next-device` is set, forward the `Clear KV Cache` packet downstream as well.
    - `0x03` (Ping): reply with Pong/Ack immediately so Host can verify worker liveness before serving.

## Edge Cases & Constraints

- **Zero vLLM/CUDA dependency:** Must run cleanly on macOS with only PyTorch + `safetensors` (and optionally `transformers` for config parsing if needed, or pure `json` config loading).
- **Pluggable Backend Abstraction:** Separate TCP framing/server loop (`server.py`) from model/KV execution via a small `WorkerBackend` interface (`forward(req_id, seq_pos, hidden_states, residual) -> (hidden_states, residual)` and `clear_kv(req_id)`) so `FEAT-006` can plug in an MLX / `vllm-metal` backend cleanly.
- **Apple Silicon MPS `bfloat16` compatibility:** Verify PyTorch MPS support for `bfloat16` at startup; if unsupported on the installed PyTorch/macOS version (or if `--dtype float16` is set), convert incoming tensors to the worker's compute dtype and cast back to the packet's wire dtype before sending back.
- **Chunked prefill & non-zero `seq_pos`:** Causal attention mask during prefill must handle `seq_pos > 0` correctly (query positions `seq_pos .. seq_pos + seq_len - 1` attending to key positions `0 .. seq_pos + seq_len - 1`).
- **Connection resilience:** If the Host restarts or reconnects, the worker loop must accept new connections cleanly without crashing.

## Acceptance Criteria

1. Partial loader opens ONLY the safetensors files needed for `--np-local-layers start:end` (verified via unit test with a multi-shard synthetic checkpoint and mock/spied file opens).
2. Numerical parity test: split a small Llama-style and Qwen2/Qwen3-style model (synthetic or tiny HF checkpoint) into local layers `[0..K)` + worker layers `[K..N)`, run prefill (`seq_len > 1`) followed by multiple decode steps (`seq_len == 1`), and verify outputs match the unsplit full reference model within floating-point tolerance (`atol`/`rtol`) and yield identical argmax tokens.
3. KV cache lifecycle test: verify memory entries are created on Forward, reused across decode steps, and completely removed on `Clear KV Cache` (`0x02`).
4. Multi-hop chain test: verify 2 chained worker instances (`listen -> next-device -> host-device`) forward activations and propagate `Clear KV Cache` cleanly over localhost.
5. Runs cleanly on CPU (CI/dev) and MPS (macOS Apple Silicon when available), and passes `pre-commit` / linting checks.
