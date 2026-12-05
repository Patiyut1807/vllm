# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event

import pytest
import torch
from safetensors.torch import save_file
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from np_core import NPTransport
from np_worker import model_shard
from np_worker.__main__ import main
from np_worker.backend import TorchBackend
from np_worker.server import serve

DEVICE = os.environ.get("NP_WORKER_TEST_DEVICE", "cpu")


def tiny_model(architecture):
    kwargs = dict(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=80,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    if architecture == "llama":
        config = LlamaConfig(
            **kwargs,
            rope_parameters={
                "rope_type": "llama3",
                "rope_theta": 100.0,
                "factor": 8.0,
                "original_max_position_embeddings": 8,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
            },
        )
        model_type = LlamaForCausalLM
    elif architecture == "qwen2":
        kwargs["num_key_value_heads"] = 1
        config = Qwen2Config(**kwargs)
        model_type = Qwen2ForCausalLM
    else:
        config = Qwen3Config(**kwargs, head_dim=12, attention_bias=True)
        model_type = Qwen3ForCausalLM
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = model_type(config).eval()
    model.config.architectures = [model_type.__name__]
    return model


def test_only_assigned_shards_and_tensors_are_loaded(tmp_path, monkeypatch):
    reference = tiny_model("llama")
    reference.config.to_json_file(tmp_path / "config.json")
    state = reference.state_dict()
    selected = {name for name in state if name.startswith("model.layers.1.")}
    projection = "model.layers.1.self_attn.q_proj.weight"
    weight_map = {
        name: "other.safetensors"
        if name not in selected
        else "projections.safetensors"
        if name == projection
        else "assigned.safetensors"
        for name in state
    }
    weight_map["model.embed_tokens.weight"] = "assigned.safetensors"
    for shard in set(weight_map.values()):
        save_file(
            {name: state[name] for name in state if weight_map[name] == shard},
            tmp_path / shard,
        )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    opened, loaded = [], []
    open_safetensors = model_shard.safe_open

    class RecordReads:
        def __init__(self, shard):
            self.shard = shard

        def __getattr__(self, name):
            return getattr(self.shard, name)

        def get_tensor(self, name):
            loaded.append(name)
            return self.shard.get_tensor(name)

    @contextmanager
    def track_reads(path, **kwargs):
        opened.append(Path(path).name)
        with open_safetensors(path, **kwargs) as shard:
            yield RecordReads(shard)

    monkeypatch.setattr(model_shard, "safe_open", track_reads)
    worker = TorchBackend(tmp_path, 1, 2, DEVICE, "auto")

    assert sorted(opened) == ["assigned.safetensors", "projections.safetensors"]
    assert set(loaded) == selected
    weights = worker.model.layers.state_dict()
    assert set(weights) == {name.removeprefix("model.layers.") for name in selected}
    torch.testing.assert_close(
        weights[projection.removeprefix("model.layers.")].cpu(), state[projection]
    )


@pytest.mark.parametrize("architecture", ["llama", "qwen2", "qwen3"])
@torch.inference_mode()
def test_split_logits_match_reference_across_prefill_and_decode(architecture, tmp_path):
    reference = tiny_model(architecture)
    reference.save_pretrained(tmp_path)
    local = TorchBackend(tmp_path, 0, 1, DEVICE, "float32")
    worker = TorchBackend(tmp_path, 1, 3, DEVICE, "float32")
    input_ids = torch.tensor([[2, 16, 4, 8, 25, 7, 3, 0, 12, 21, 10, 17]])
    req_id = 2**64 - 1
    start = 0
    for length in (4, 6, 1, 1):
        end = start + length
        embeddings = reference.model.embed_tokens(input_ids[:, start:end])
        hidden, residual = local.forward(req_id, start, embeddings, None)
        hidden, residual = worker.forward(req_id, start, hidden, residual)
        logits = reference.lm_head(reference.model.norm(hidden + residual))
        expected = reference(input_ids[:, :end], use_cache=False).logits[:, start:end]
        torch.testing.assert_close(logits, expected, atol=2e-6, rtol=1e-5)
        assert torch.equal(logits.argmax(dim=-1), expected.argmax(dim=-1))
        start = end


@pytest.mark.parametrize("compute_dtype", ["float16", "bfloat16"])
@torch.inference_mode()
def test_cache_lifecycle_and_bfloat16_wire_dtype(tmp_path, compute_dtype):
    reference = tiny_model("qwen3").bfloat16()
    reference.save_pretrained(tmp_path)
    worker = TorchBackend(tmp_path, 0, 2, DEVICE, compute_dtype)
    generator = torch.Generator().manual_seed(73)
    hidden = torch.randn(4, 64, dtype=torch.bfloat16, generator=generator)
    assert worker.forward(1, 0, hidden[:2], None)[0].shape == (2, 64)
    worker.forward(2, 0, hidden[:3], None)

    # The prefill prefix affects decode, and request 2 keeps its own prefix.
    output = worker.forward(1, 2, hidden[2:3], None)
    assert all(t.dtype == hidden.dtype and t.is_contiguous() for t in output)
    fresh_output = worker.forward(3, 0, hidden[2:3], None)
    assert not torch.equal(output[0], fresh_output[0])

    worker.clear_kv(1)
    worker.clear_kv(1)
    with pytest.raises(ValueError, match="missing a prefix"):
        worker.forward(1, 3, hidden[3:], None)
    worker.forward(2, 3, hidden[3:], None)
    restarted = worker.forward(1, 0, hidden[2:3], None)
    for actual, expected in zip(restarted, fresh_output):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.inference_mode()
def test_workers_chain_forward_clear_and_reconnect(tmp_path):
    reference = tiny_model("llama")
    reference.save_pretrained(tmp_path)
    first = TorchBackend(tmp_path, 0, 1, DEVICE, "float32")
    last = TorchBackend(tmp_path, 1, 3, DEVICE, "float32")
    unsplit = TorchBackend(tmp_path, 0, 3, DEVICE, "float32")
    hidden = reference.model.embed_tokens(torch.tensor([1, 7, 13, 8]))
    req_id = 31
    stop = Event()

    with (
        NPTransport(listen_addr="127.0.0.1:0", timeout=5) as host,
        NPTransport(
            next_device=host.bound_address_str, listen_addr="127.0.0.1:0", timeout=1
        ) as last_transport,
        NPTransport(
            next_device=last_transport.bound_address_str,
            listen_addr="127.0.0.1:0",
            timeout=1,
        ) as first_transport,
        ThreadPoolExecutor(max_workers=2) as threads,
    ):
        running = (
            threads.submit(
                serve, first, first_transport, forward_clear=True, stop=stop
            ),
            threads.submit(serve, last, last_transport, forward_clear=False, stop=stop),
        )
        try:
            with NPTransport(
                next_device=first_transport.bound_address_str, timeout=5
            ) as upstream:
                upstream.ping(req_id)
                upstream.send_tensor(req_id, 0, hidden[:2])
                actual = host.recv_tensor(req_id)
            for tensor, expected in zip(
                actual, unsplit.forward(req_id, 0, hidden[:2], None)
            ):
                torch.testing.assert_close(tensor, expected)

            with NPTransport(
                next_device=first_transport.bound_address_str, timeout=5
            ) as upstream:
                upstream.send_tensor(req_id, 2, hidden[2:3])
                actual = host.recv_tensor(req_id)
                for tensor, expected in zip(
                    actual, unsplit.forward(req_id, 2, hidden[2:3], None)
                ):
                    torch.testing.assert_close(tensor, expected)

                upstream.send_clear_kv(req_id)
                upstream.send_tensor(req_id + 1, 0, hidden[:1])
                host.recv_tensor(req_id + 1)
        finally:
            stop.set()
            for task in running:
                task.result(timeout=5)

    for worker in (first, last):
        with pytest.raises(ValueError, match="missing a prefix"):
            worker.forward(req_id, 3, hidden[3:], None)


def test_missing_mlx_fails_with_install_hint(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.delitem(sys.modules, "np_worker.mlx_backend", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "np_worker",
            *("--model", str(tmp_path), "--backend", "mlx"),
            *("--np-local-layers", "0:1", "--listen", "127.0.0.1:0"),
            *("--host-device", "127.0.0.1:1"),
        ],
    )
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 1
    assert "uv pip install mlx" in capsys.readouterr().err
