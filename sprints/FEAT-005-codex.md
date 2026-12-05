# Sprint Report: FEAT-005

- **Assignee:** codex
- **Base Branch:** main
- **Work Branch:** feat/FEAT-005-np-e2e-validation-benchmark
- **Completed At:** 2026-12-06T04:28:10+07:00

## Summary of Changes

- Added `scripts/np_validate.py` for NP Ping, decode and prefill round trips,
  greedy token parity, streaming latency, and memory-weighted layer splits
  for two or more devices.
- Added a synthetic Llama loopback test that launches unsplit and split vLLM
  servers and a real NP worker. The test compares greedy tokens and checks
  that the worker frees its request cache after completion and disconnect.
- Added Buildkite test selection, installed package discovery for the NP
  modules, and a deployment guide for Torch MPS and optional MLX workers.

## Verification

- Built and installed the editable vLLM CPU package on Apple M4 with
  Python 3.13.9 and PyTorch 2.15.0.
- At code commit `3b8e19e46f`, ran the following from the worktree with
  `.venv/bin` on `PATH`. Pytest reported `71 passed in 63.77s (0:01:03)`.

  ```bash
  .venv/bin/python -m pytest -q tests/distributed/test_np_core.py \
    tests/distributed/test_network_parallel_stage.py \
    tests/distributed/test_np_e2e.py tests/np_worker
  ```

- Confirmed the installed `np_core` and `np_worker` imports from a directory
  outside the checkout.
- Ran Ping and both preflight tensor sizes on loopback using separate real
  worker and echo processes. The returned tensor bytes matched.
- Ran the applicable pre-commit hooks. The existing
  `Network Parallelism Architecture.pdf` fails the repository-wide
  `check-filenames` hook.

## Notes / Breaking Changes

- FEAT-002 and FEAT-004 are included as dependency merges on the feature
  branch. FEAT-005 covers validation, packaging, and deployment guidance.
- CUDA, physical PC-to-Mac LAN throughput, and 70B quantized inference were
  outside the local CPU verification. The MLX and vLLM-Metal examples depend
  on the corresponding FEAT-006 support.
- Checked open issues and pull requests for FEAT-005 in the fork and for
  duplicate NP validation tooling upstream. Codex assisted with implementation
  and verification.
