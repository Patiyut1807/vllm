# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare NP worker backends on one layer slice, e.g. torch MPS vs MLX.

Run from the repository root:
    python benchmarks/benchmark_np_worker_backends.py --model /path/to/model \
        --np-local-layers 0:8 --backends torch mlx
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from np_worker.__main__ import BACKENDS, _layers  # noqa: E402


def bench(backend, hidden_size: int, args) -> tuple[float, float]:
    dtype = getattr(torch, args.wire_dtype)
    prompt = torch.randn(args.prompt_len, hidden_size).to(dtype)
    token = torch.randn(1, hidden_size).to(dtype)
    prefill, decode = [], []
    for req_id in range(args.repeats):
        begin = time.perf_counter()
        backend.forward(req_id, 0, prompt, None)
        prefill.append(time.perf_counter() - begin)
        for pos in range(args.prompt_len, args.prompt_len + args.decode_steps):
            begin = time.perf_counter()
            backend.forward(req_id, pos, token, None)
            decode.append(time.perf_counter() - begin)
        backend.clear_kv(req_id)
    # The first request warms up kernels and allocators.
    return (
        statistics.median(prefill[1:] or prefill) * 1e3,
        statistics.median(decode[args.decode_steps :] or decode) * 1e3,
    )


def memory_gb(name: str) -> float:
    """Peak memory allocated by MLX or the torch accelerator."""
    if name == "mlx":
        import mlx.core as mx

        return mx.get_peak_memory() / 2**30
    if torch.accelerator.is_available():
        return torch.accelerator.max_memory_allocated() / 2**30
    return float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--np-local-layers", required=True, type=_layers)
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=["torch"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--wire-dtype", default="bfloat16")
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    print("backend  prefill_ms  decode_ms  memory_gb")
    for name in args.backends:
        backend = BACKENDS[name](
            args.model, *args.np_local_layers, args.device, args.dtype
        )
        prefill, decode = bench(backend, backend.hidden_size, args)
        print(f"{name:7}  {prefill:10.2f}  {decode:9.2f}  {memory_gb(name):9.2f}")
        del backend


if __name__ == "__main__":
    main()
