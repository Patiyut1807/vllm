# Sprint Report: FEAT-002

- **Assignee:** codex
- **Base Branch:** main
- **Work Branch:** feat/FEAT-002-np-standalone-worker
- **Completed At:** 2026-12-06T03:39:01+07:00

## Summary of Changes

- Added the standalone `python -m np_worker` CLI, selective safetensors loader,
  and Torch backend for Llama, Qwen2, and Qwen3 on CPU, MPS, and CUDA.
- Preserved the vLLM residual pair across layers, with RoPE, grouped-query
  attention, and per-request KV buffers for chunked prefill and decode.
- Integrated FEAT-001 transport for forwarding activations, acknowledging
  pings, propagating KV clears and accepting reconnects.
- Added a usage guide and wired standalone tests into Buildkite's CPU job.

## Verification

Validated combined head `e8a8ac12e4` on Apple M4 using Python 3.13.9,
PyTorch 2.8.0 and Transformers 5.25.1.

- `.venv/bin/python -m pytest --noconftest -q tests/distributed/test_np_core.py tests/np_worker/test_np_worker.py`
  returned `45 passed in 17.31s`.
- `NP_WORKER_TEST_DEVICE=mps .venv/bin/python -m pytest --confcutdir=tests/np_worker -q tests/np_worker`
  returned `7 passed in 21.46s`.
- Started the packaged CLI on MPS with a legacy Llama 3 config, checked Ping
  and Forward over localhost, and matched reference logits.
- Python compile checks, Ruff, and the applicable pre-commit checks passed
  with `check-filenames` excluded. The full hook run flags the tracked
  `Network Parallelism Architecture.pdf` on the base branch.
- The Buildkite CPU test mapping passed pre-commit validation. The local
  Docker daemon was unavailable, so the CPU image was not built locally.

## Notes / Breaking Changes

- The worker uses the existing FEAT-001 wire format. The feature branch includes
  dependency commit `25da4c968e` so it can run independently of the base branch.
- The Torch backend accepts unquantized checkpoints with full causal attention
  and standard or Llama 3 RoPE. CUDA and the vLLM Host integration were not
  exercised on this Mac.
- The worker serves trusted peers over an isolated network. The host owns
  request lifetimes and clears KV buffers on completion or abandonment.
- Reviewed related open issues and pull requests in the fork and upstream. The
  upstream Gloo deployment change in #61103 addresses a different path.
  Codex assisted with implementation and verification.
