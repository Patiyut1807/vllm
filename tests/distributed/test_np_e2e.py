# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import subprocess
import sys
import time
from argparse import Namespace
from pathlib import Path
from threading import Event

import httpx
import pytest
import regex as re
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, TokenizersBackend

from scripts.np_validate import _complete, _difference
from tests.utils import RemoteOpenAIServer
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

VOCAB_SIZE = 64
LAYERS = 4
CLEAR = re.compile(r"Cleared KV request (\d+): removed=(\w+), active_requests=(\d+)")


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    path = tmp_path / "model"
    config = LlamaConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        eos_token_id=None,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        LlamaForCausalLM(config).save_pretrained(path)
    vocab = {f"token{i}": i for i in range(VOCAB_SIZE)}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="token0"))
    TokenizersBackend(tokenizer_object=tokenizer, unk_token="token0").save_pretrained(
        path
    )
    return path


def _wait_for_log(path, process, matches):
    deadline = time.monotonic() + 30
    delay = Event()
    while process.poll() is None and time.monotonic() < deadline:
        log = path.read_text()
        if result := matches(log):
            return result
        delay.wait(0.05)
    pytest.fail(
        f"Expected worker log event (exit={process.poll()}):\n{path.read_text()}"
    )


@pytest.fixture(params=["torch", "mlx"])
def worker(checkpoint: Path, tmp_path: Path, request: pytest.FixtureRequest):
    backend = request.param
    if backend == "mlx":
        pytest.importorskip("mlx.core")
    host_device = f"127.0.0.1:{get_open_port()}"
    logs = tmp_path / "np_worker.log"
    cmd = [
        sys.executable,
        "-c",
        (
            "import logging; from np_worker.__main__ import main; "
            "logging.basicConfig(level=logging.DEBUG); main()"
        ),
        "--model",
        str(checkpoint),
        "--backend",
        backend,
        "--device",
        "cpu" if backend == "torch" else "mps",
        "--dtype",
        "float32",
        "--np-local-layers",
        f"{LAYERS // 2}:{LAYERS}",
        "--listen",
        "127.0.0.1:0",
        "--host-device",
        host_device,
    ]
    with (
        logs.open("w") as stream,
        subprocess.Popen(
            cmd,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        ) as process,
    ):
        try:
            address = _wait_for_log(
                logs, process, re.compile(r"Listening on (127\.0\.0\.1:\d+)").search
            ).group(1)
            yield address, host_device, process, logs
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()


def _check_clear(path, process, observed):
    events = _wait_for_log(
        path, process, lambda log: CLEAR.findall(log)[len(observed) :]
    )
    assert len(events) == 1
    req_id, removed, count = events[0]
    assert (removed, count) == ("True", "0"), path.read_text()
    assert req_id not in observed
    observed.add(req_id)


def test_np_loopback_greedy_parity_and_kv_cleanup(checkpoint, worker):
    long_prompt = [i % (VOCAB_SIZE - 3) + 3 for i in range(96)]
    prompts = ([3, 9, 7], long_prompt, long_prompt)
    args = Namespace(
        model=str(checkpoint), openai_only=False, seed=42, max_tokens=8, timeout=30.0
    )
    serve_args = [
        "--enforce-eager",
        "--max-num-seqs",
        "1",
        "--max-model-len",
        "256",
        "--dtype",
        "float32",
        "--generation-config",
        "vllm",
        "--logprobs-mode",
        "raw_logits",
        "--max-logprobs",
        "-1",
        "--max-num-batched-tokens",
        "256",
    ]
    if current_platform.is_cuda():
        serve_args += ["--attention-backend", "TRITON_ATTN"]
    venv_bin = str(Path(sys.executable).parent)
    current_path = os.environ.get("PATH", "")
    env = {
        "PATH": f"{venv_bin}{os.pathsep}{current_path}" if current_path else venv_bin,
        "VLLM_CPU_KVCACHE_SPACE": "1",
        "OMP_NUM_THREADS": "2",
    }
    if current_platform.is_cpu():
        env["TORCHDYNAMO_DISABLE"] = "1"
    with RemoteOpenAIServer(str(checkpoint), serve_args, env_dict=env) as server:
        baseline = [
            _complete(server.url_for("v1/completions"), prompt, args, logprobs=-1)
            for prompt in prompts
        ]

    address, host_device, process, logs = worker
    np_args = [
        "--np-enable",
        "--enable-prefix-caching",
        "--np-local-layers",
        f"0:{LAYERS // 2}",
        "--next-device",
        address,
        "--host-device",
        host_device,
    ]
    observed: set[str] = set()
    with RemoteOpenAIServer(
        str(checkpoint), serve_args + np_args, env_dict=env
    ) as server:
        url = server.url_for("v1/completions")
        for expected, prompt in zip(baseline, prompts):
            actual = _complete(url, prompt, args, logprobs=-1)
            assert len(actual.tokens) == len(expected.tokens) == args.max_tokens
            difference = _difference(expected, actual, score_label="logit")
            assert difference is None, difference
            _check_clear(logs, process, observed)

        with httpx.stream(
            "POST",
            url,
            json={
                "model": args.model,
                "prompt": prompts[0],
                "temperature": 0,
                "seed": args.seed,
                "max_tokens": 192,
                "stream": True,
                "return_token_ids": True,
            },
            timeout=args.timeout,
        ) as response:
            response.raise_for_status()
            first = next(
                line for line in response.iter_lines() if line.startswith("data: ")
            )
            choice = json.loads(first[6:])["choices"][0]
            assert choice["token_ids"] and choice["finish_reason"] is None
        _check_clear(logs, process, observed)
