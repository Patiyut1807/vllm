<!--
TASK_ID: FEAT-005
STATUS: DONE
SPEC_VERSION: 2
ASSIGNEE: codex
BASE_BRANCH: main
WORK_BRANCH: feat/FEAT-005-np-e2e-validation-benchmark
SPRINT_REPORT: sprints/FEAT-005-codex.md
UPDATED_AT: 2026-12-06T04:28:10+07:00
HANDOFF_NOTE: none
-->

# FEAT-005: Cross-Device E2E Validation, Parity Suite & Deployment Tooling

## Overview

Deliver end-to-end verification tests, cross-device diagnostic/validation scripts, and deployment guidance to validate Network Parallelism (NP) from single-machine loopback all the way to real cross-device inference (e.g., PC with 2x RTX 5070 Ti CUDA running vLLM Host + MacBook Pro M4 24GB running standalone `np_worker` over LAN TCP).

## Dependencies

- `FEAT-002` (`np_worker` standalone worker).
- `FEAT-004` (vLLM Host `NetworkParallelStage`, model hook & KV cache lifecycle).
- Optional: `FEAT-006` (`vllm-metal` / MLX Mac backend, for benchmarking PyTorch MPS vs MLX/Metal on Apple Silicon).

## Requirements

### 1. Automated Loopback E2E Equivalence Test

Create an automated pytest E2E suite (runnable on a single machine without requiring 2 physical devices) that:

- Spawns a real `np_worker` subprocess on `127.0.0.1` holding the upper half of a small Llama/Qwen model (e.g., a tiny local checkpoint or configurable test model).
- Runs vLLM Host with `--np-enable`, `--np-local-layers 0:K`, `--enforce-eager`, `--max-num-seqs 1` pointing to the local `np_worker`.
- Executes greedy generation (`temperature=0`, deterministic sampling) across multiple prompts (short + longer prefill, multi-token decode) and asserts **100% token-for-token parity** against a standard unsplit vLLM baseline run of the same model.
- Runs multiple sequential requests and verifies that `Clear KV Cache` (`0x02`) is received after each request so worker KV cache entry count returns to `0` (no memory leak).

### 2. Cross-Device Pre-flight & Parity Validation Script

Provide a CLI validation tool (e.g., `scripts/np_validate.py`) for real PC + Mac setups:

- **Network Pre-flight (`--mode preflight`):**
    - Sends `Ping` (`0x03`) to `--next-device` and verifies connectivity.
    - Measures roundtrip TCP latency and effective bandwidth for decode-sized `(1, 1, hidden_dim)` and prefill-sized `(1, 2048, hidden_dim)` tensors over the actual LAN link.
- **Parity & Latency Comparison (`--mode parity`):**
    - Queries two OpenAI-compatible endpoints (or runs baseline vs NP server) with identical prompts at `temperature=0`, compares generated tokens/text 100%, and reports TTFT (Time to First Token), ITL (Inter-Token Latency), and tokens/sec.
- **Layer Split Helper (`--mode plan-split`):**
    - Given `--model` (or `num_hidden_layers`) and target device memory budgets (e.g., PC 32GB VRAM + Mac 24GB Unified Memory -> ~55% / ~45% split), prints the recommended `--np-local-layers` ranges and exact Host + Worker launch commands (including multi-GPU `PP=2` / `TP=2` on Host and optional 3+ node chains).

### 3. Usage Documentation & Troubleshooting Guide

Add a concise markdown guide (e.g., `docs/usage/network_parallelism.md` or README in the NP package) covering:

- Prerequisites for Host (vLLM + CUDA or `vllm-metal` on macOS) and Worker (macOS PyTorch MPS / MLX via `--backend mlx` or `vllm-metal`).
- Step-by-step launch commands for:
  1. Small model validation (e.g., Llama-3-8B / Qwen2.5-7B 50/50 split with `temperature=0`).
  2. Large model split (e.g., 70B+ quantized split ~55% on 2x RTX 5070 Ti + ~45% on Mac M4 24GB, covering both `--backend torch` MPS and `--backend mlx` / `vllm-metal`).
  3. Multi-worker chain (>2 devices using `--next-device`, including Mac+Mac via `vllm-metal`).
- Known PoC constraints (`--enforce-eager`, `--max-num-seqs 1`, MPS `bfloat16` caveats, firewall/port tips).

## Edge Cases & Constraints

- **CI-Friendly Tests:** Automated E2E tests must work with tiny synthetic/HF models on CPU or single GPU without downloading huge checkpoints by default; larger 7B/8B/70B cross-device tests should be opt-in via environment variable or CLI flag.
- **Deterministic Comparison:** Always fix `temperature=0` (and `seed`) when checking 100% token parity; note minor fp16/bf16 rounding edge cases on MPS if `--dtype` conversion is used, and report max logit diff if token mismatch occurs to aid debugging.
- **Clean Process Teardown:** E2E test fixtures must reliably terminate worker subprocesses and release bound TCP ports even on test failure.

## Acceptance Criteria

1. Automated loopback E2E test passes via `.venv/bin/python -m pytest`, proving 100% greedy (`temperature=0`) token match between unsplit baseline and NP split execution across multiple sequential requests.
2. E2E test verifies remote worker KV cache is empty after requests complete/abort.
3. `scripts/np_validate.py` supports `preflight`, `parity`, and `plan-split` modes with clean CLI help and unit/smoke test coverage.
4. Documentation clearly provides copy-pasteable launch commands for PC (Host) + Mac M4 (Worker) for both 7B/8B parity validation and 70B+ layer-split runs.
5. All tests and `pre-commit` checks pass cleanly.
