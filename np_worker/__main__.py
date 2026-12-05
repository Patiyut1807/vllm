# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import logging
from pathlib import Path

from .backend import TorchBackend
from .model_shard import DTYPES


def _mlx_backend(*args):
    from .mlx_backend import MlxBackend

    return MlxBackend(*args)


BACKENDS = {"torch": TorchBackend, "mlx": _mlx_backend}


def _layers(value: str) -> tuple[int, int]:
    try:
        start, end = map(int, value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a layer slice start:end") from exc
    if not 0 <= start < end:
        raise argparse.ArgumentTypeError("expected 0 <= start < end")
    return start, end


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m np_worker", description="Run a standalone NP decoder worker."
    )
    parser.add_argument(
        "--model", required=True, type=Path, help="Local HF model directory"
    )
    parser.add_argument(
        "--backend", choices=BACKENDS, default="torch", help="Execution backend"
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
        help="Compute device",
    )
    parser.add_argument(
        "--dtype", choices=("auto", *DTYPES), default="auto", help="Compute dtype"
    )
    parser.add_argument(
        "--np-local-layers",
        required=True,
        type=_layers,
        metavar="START:END",
        help="Zero-indexed layer range with exclusive end",
    )
    parser.add_argument(
        "--listen", required=True, metavar="HOST:PORT", help="Worker listen address"
    )
    parser.add_argument(
        "--mlx-cache-limit-gb",
        type=float,
        metavar="GB",
        help="Cap the MLX buffer cache to reduce unified memory pressure",
    )
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument(
        "--host-device", metavar="HOST:PORT", help="Host return address"
    )
    destination.add_argument(
        "--next-device", metavar="HOST:PORT", help="Next worker address"
    )
    args = parser.parse_args()
    if args.mlx_cache_limit_gb is not None and args.backend != "mlx":
        parser.error("--mlx-cache-limit-gb requires --backend mlx")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from np_core import NPError, NPTransport, parse_address

    from .server import serve

    try:
        parse_address(args.listen, allow_ephemeral_port=True)
        address = args.next_device or args.host_device
        parse_address(address)
        if args.mlx_cache_limit_gb is not None:
            from .mlx_backend import mx

            mx.set_cache_limit(int(args.mlx_cache_limit_gb * 2**30))
        backend = BACKENDS[args.backend](
            args.model, *args.np_local_layers, args.device, args.dtype
        )
        with NPTransport(next_device=address, listen_addr=args.listen) as transport:
            serve(backend, transport, forward_clear=args.next_device is not None)
    except (NPError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"np_worker: {exc}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
