# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate an NP deployment from a repository checkout."""

import argparse
import json
import math
import os
import shlex
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

DTYPES = ("float16", "bfloat16", "float32")
PROMPTS = (
    "The capital of Thailand is",
    "Red, green, and blue are primary colors of light. " * 32
    + "When red and green light are combined, the resulting color is",
)


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def _worker(value: str) -> tuple[str, float]:
    address, sep, memory = value.partition("=")
    if not address or not sep:
        raise argparse.ArgumentTypeError("expected HOST:PORT=GiB")
    return address, _positive_float(memory)


def _echo(args: argparse.Namespace) -> int:
    from np_core import NPTransport, OpCode, TransportTimeoutError

    with NPTransport(
        next_device=args.host_device, listen_addr=args.echo_listen, timeout=args.timeout
    ) as transport:
        print(f"NP echo listening on {transport.bound_address_str}", flush=True)
        while True:
            try:
                header, payload = transport.recv_packet()
            except TransportTimeoutError:
                continue
            if header.op_code == OpCode.FORWARD:
                transport.send_packet(header, payload)


def _preflight(args: argparse.Namespace) -> int:
    import torch

    from np_core import NPTransport, prepare_forward_buffers

    if args.echo_listen:
        if not args.host_device:
            raise ValueError("--echo-listen requires --host-device")
        return _echo(args)
    if not args.next_device:
        raise ValueError("preflight requires --next-device to ping a worker")
    if not args.ping_only and not (args.echo_device and args.host_device):
        raise ValueError("tensor measurements require --echo-device and --host-device")

    with NPTransport(
        next_device=args.next_device,
        timeout=args.timeout,
        connect_timeout=args.timeout,
    ) as worker:
        ping_ms = median(worker.ping() for _ in range(args.samples)) * 1e3
    print(f"Ping {args.next_device}: median RTT {ping_ms:.3f} ms")
    if args.ping_only:
        return 0

    with NPTransport(
        next_device=args.echo_device,
        listen_addr=args.host_device,
        timeout=args.timeout,
        connect_timeout=args.timeout,
    ) as transport:
        transport.connect()
        for seq_len in (1, 2048):
            shape = (1, seq_len, args.hidden_dim)
            hidden = torch.ones(shape, dtype=getattr(torch, args.dtype))
            residual = torch.zeros_like(hidden)
            header, _, _, payload = prepare_forward_buffers(0, 0, hidden, residual)
            expected = b"".join(payload)
            elapsed = []
            for _ in range(args.samples + 1):
                start = time.perf_counter()
                transport.send_packet(header, payload)
                returned_header, returned_payload = transport.recv_packet()
                elapsed.append(time.perf_counter() - start)
                if returned_header != header or returned_payload != expected:
                    raise ValueError("NP echo returned different tensor data")
            rtt = median(elapsed[1:])
            mbps = 2 * header.payload_nbytes / (rtt * 1e6)
            print(f"{shape}: median RTT {rtt * 1e3:.3f} ms, {mbps:.2f} MB/s")
    return 0


@dataclass
class Completion:
    text: str = ""
    tokens: list[int | str] = field(default_factory=list)
    top_logprobs: list[dict[str, float] | None] = field(default_factory=list)
    arrivals: list[tuple[float, int]] = field(default_factory=list)

    def timing(self) -> str:
        first, _ = self.arrivals[0]
        last, _ = self.arrivals[-1]
        intervals = len(self.arrivals) - 1
        itl = f"{1e3 * (last - first) / intervals:.2f} ms" if intervals else "n/a"
        if any(count > 1 for _, count in self.arrivals):
            itl = "n/a (multiple tokens in one event)"
        return (
            f"TTFT {1e3 * first:.2f} ms, mean ITL {itl}, "
            f"{len(self.tokens) / last:.2f} tokens/s"
        )


def _complete(
    url: str, prompt: str | list[int], args: argparse.Namespace, *, logprobs: int = 5
) -> Completion:
    import httpx

    body = {
        "model": args.model,
        "prompt": prompt,
        "temperature": 0,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "logprobs": logprobs,
        "stream": True,
    }
    if not args.openai_only:
        body.update(return_token_ids=True, return_tokens_as_token_ids=True)
    headers = {"Accept": "text/event-stream"}
    if key := os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    try:
        with httpx.Client(timeout=args.timeout) as client:
            start = time.perf_counter()
            with client.stream("POST", url, json=body, headers=headers) as response:
                response.raise_for_status()
                return _read_completion(response.iter_lines(), args.openai_only, start)
    except (httpx.HTTPError, ValueError) as exc:
        raise ValueError(f"{url}: {exc}") from exc


def _read_completion(
    lines: Iterable[str], openai_only: bool, start: float
) -> Completion:
    result = Completion()
    for line in lines:
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            if not result.tokens:
                raise ValueError("stream returned no tokens")
            return result
        event = json.loads(data)
        if error := event.get("error"):
            raise ValueError(str(error))
        if not (choices := event.get("choices")):
            continue
        choice = choices[0]
        logprobs = choice.get("logprobs") or {}
        tokens = logprobs.get("tokens") if openai_only else choice.get("token_ids")
        result.text += choice.get("text") or ""
        if tokens:
            result.tokens.extend(tokens)
            result.top_logprobs.extend(
                logprobs.get("top_logprobs") or [None] * len(tokens)
            )
            result.arrivals.append((time.perf_counter() - start, len(tokens)))
    raise ValueError("stream closed before [DONE]")


def _difference(
    baseline: Completion, split: Completion, *, score_label: str = "logprob"
) -> str | None:
    index = 0
    for left, right in zip(baseline.tokens, split.tokens):
        if left != right:
            break
        index += 1
    else:
        if len(baseline.tokens) == len(split.tokens):
            return None if baseline.text == split.text else "generated text differs"

    info = f"first token mismatch at index {index}, "
    info += f"{baseline.tokens[index : index + 1]} != {split.tokens[index : index + 1]}"
    if index < min(len(baseline.tokens), len(split.tokens)):
        left_probs = baseline.top_logprobs[index] or {}
        right_probs = split.top_logprobs[index] or {}
        differences = [
            abs(left_probs[token] - right_probs[token])
            for token in left_probs.keys() & right_probs.keys()
        ]
        if differences:
            info += f"; max shared top-token {score_label} diff {max(differences):.6g}"
    return info


def _parity(args: argparse.Namespace) -> int:
    if not all((args.baseline_url, args.np_url, args.model)):
        raise ValueError("parity requires --baseline-url, --np-url, and --model")
    matched = 0
    prompts = args.prompt or PROMPTS
    for index, prompt in enumerate(prompts, start=1):
        baseline = _complete(args.baseline_url, prompt, args)
        split = _complete(args.np_url, prompt, args)
        difference = _difference(baseline, split)
        print(f"Prompt {index} baseline: {baseline.timing()}")
        print(f"Prompt {index} NP:       {split.timing()}")
        if difference:
            print(f"Prompt {index} FAIL: {difference}")
        else:
            matched += 1
            print(f"Prompt {index} PASS: {len(baseline.tokens)} tokens and text match")
    print(f"Exact parity: {matched}/{len(prompts)} prompts")
    return int(matched != len(prompts))


def _layer_count(model: str) -> int:
    config = Path(model) / "config.json"
    if config.is_file():
        values = json.loads(config.read_text())
    else:
        from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

        values = get_hf_file_to_dict("config.json", model)
    values = values or {}
    count = (values.get("text_config") or values).get("num_hidden_layers")
    if type(count) is not int or count <= 0:
        raise ValueError(f"{model}: no positive num_hidden_layers in config.json")
    return count


def _plan_split(args: argparse.Namespace) -> int:
    if not (args.model and args.host_gib and args.host_device and args.worker):
        raise ValueError(
            "plan-split requires --model, --host-gib, --host-device, --worker"
        )
    from np_core import parse_address

    devices, worker_gib = zip(*args.worker)
    addresses = [args.host_device, *devices]
    if len({parse_address(address) for address in addresses}) != len(addresses):
        raise ValueError("NP addresses must be distinct")
    count = args.num_hidden_layers or _layer_count(args.model)
    budgets = (args.host_gib, *worker_gib)
    if count < len(budgets):
        raise ValueError("the model needs at least one layer per device")
    total = sum(budgets)
    quotas = [count * (memory / total) for memory in budgets]
    layers = [max(1, int(quota)) for quota in quotas]
    while sum(layers) < count:
        i = max(range(len(layers)), key=lambda i: quotas[i] - layers[i])
        layers[i] += 1
    while sum(layers) > count:
        i = max(
            (i for i, size in enumerate(layers) if size > 1),
            key=lambda i: layers[i] - quotas[i],
        )
        layers[i] -= 1
    if args.pp > layers[0]:
        raise ValueError("the host needs at least one local layer per PP stage")

    host = [
        "vllm",
        "serve",
        args.model,
        "--np-enable",
        "--np-local-layers",
        f"0:{layers[0]}",
        "--next-device",
        devices[0],
        "--host-device",
        args.host_device,
        "--tensor-parallel-size",
        str(args.tp),
        "--pipeline-parallel-size",
        str(args.pp),
        "--dtype",
        args.dtype,
        "--enforce-eager",
        "--max-num-seqs",
        "1",
        "--no-enable-prefix-caching",
    ]
    print("Estimated layer allocation from available memory budgets.")
    print(f"Host:\n{shlex.join(host)}")
    start = layers[0]
    for index, address in enumerate(devices, start=1):
        end = start + layers[index]
        worker = [
            "python",
            "-m",
            "np_worker",
            "--model",
            args.worker_model or args.model,
            "--backend",
            args.worker_backend,
            "--dtype",
            args.dtype,
            "--device",
            args.worker_device,
            "--np-local-layers",
            f"{start}:{end}",
            "--listen",
            address,
        ]
        if index < len(devices):
            worker += ["--next-device", devices[index]]
        else:
            worker += ["--host-device", args.host_device]
        print(f"Worker {index}:\n{shlex.join(worker)}")
        start = end
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("preflight", "parity", "plan-split"), required=True
    )
    parser.add_argument("--model", help="Model identifier or local Host checkpoint")
    parser.add_argument("--timeout", type=_positive_float, default=30.0)
    parser.add_argument("--host-device", help="Host NP return listener address")
    parser.add_argument("--dtype", choices=DTYPES, default="float16")
    preflight = parser.add_argument_group("preflight")
    preflight.add_argument("--next-device", help="NP worker address to ping")
    preflight.add_argument("--ping-only", action="store_true")
    preflight.add_argument("--echo-device", help="Address of the NP echo listener")
    preflight.add_argument(
        "--echo-listen", help="Run the echo listener on this address"
    )
    preflight.add_argument("--hidden-dim", type=_positive_int, default=4096)
    preflight.add_argument("--samples", type=_positive_int, default=10)
    parity = parser.add_argument_group("parity")
    parity.add_argument("--baseline-url", help="Baseline /v1/completions URL")
    parity.add_argument("--np-url", help="Split /v1/completions URL")
    parity.add_argument(
        "--prompt", action="append", help="Prompt to compare; repeatable"
    )
    parity.add_argument("--max-tokens", type=_positive_int, default=16)
    parity.add_argument("--seed", type=int, default=42)
    parity.add_argument(
        "--openai-only",
        action="store_true",
        help="Use token strings from standard completion logprobs",
    )
    plan = parser.add_argument_group("plan-split")
    plan.add_argument("--num-hidden-layers", type=_positive_int)
    plan.add_argument("--host-gib", type=_positive_float)
    plan.add_argument(
        "--worker", type=_worker, action="append", metavar="HOST:PORT=GiB"
    )
    plan.add_argument("--worker-model", help="Local model path common to the workers")
    plan.add_argument(
        "--worker-device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    plan.add_argument("--worker-backend", choices=("torch", "mlx"), default="torch")
    plan.add_argument("--tp", type=_positive_int, default=1)
    plan.add_argument("--pp", type=_positive_int, default=1)
    args = parser.parse_args()
    try:
        if args.mode == "parity":
            return _parity(args)
        from np_core import NPError

        try:
            if args.mode == "preflight":
                return _preflight(args)
            return _plan_split(args)
        except NPError as exc:
            parser.exit(2, f"np_validate: {exc}\n")
    except (ImportError, OSError, ValueError) as exc:
        parser.exit(2, f"np_validate: {exc}\n")
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.exit(main())
