# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch
from safetensors.torch import save_file

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")


from test_np_worker import tiny_model  # noqa: E402

from np_core import NPTransport  # noqa: E402
from np_core.mlx import to_mlx, to_torch  # noqa: E402
from np_worker import mlx_backend  # noqa: E402
from np_worker.backend import TorchBackend  # noqa: E402
from np_worker.mlx_backend import MlxBackend  # noqa: E402
from np_worker.server import serve  # noqa: E402


def test_bfloat16_wire_roundtrip_is_bit_exact():
    bits = torch.arange(-(2**15), 2**15, dtype=torch.int32).to(torch.int16)
    tensor = bits.view(torch.bfloat16).reshape(256, 256)
    array = to_mlx(tensor)
    assert array.dtype == mx.bfloat16
    assert torch.equal(
        to_torch(array, torch.bfloat16).view(torch.int16), bits.view(256, 256)
    )


@pytest.mark.parametrize("architecture", ["llama", "qwen2", "qwen3"])
@torch.inference_mode()
def test_split_logits_match_reference_across_prefill_and_decode(architecture, tmp_path):
    reference = tiny_model(architecture)
    reference.save_pretrained(tmp_path)
    local = MlxBackend(tmp_path, 0, 1, "auto", "float32")
    worker = MlxBackend(tmp_path, 1, 3, "auto", "float32")
    input_ids = torch.tensor([[2, 16, 4, 8, 25, 7, 3, 0, 12, 21, 10, 17]])
    start = 0
    for length in (4, 6, 1, 1):
        end = start + length
        embeddings = reference.model.embed_tokens(input_ids[:, start:end])
        hidden, residual = local.forward(7, start, embeddings, None)
        hidden, residual = worker.forward(7, start, hidden, residual)
        logits = reference.lm_head(reference.model.norm(hidden + residual))
        expected = reference(input_ids[:, :end], use_cache=False).logits[:, start:end]
        torch.testing.assert_close(logits, expected, atol=1e-4, rtol=1e-4)
        assert torch.equal(logits.argmax(dim=-1), expected.argmax(dim=-1))
        start = end


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("architecture", ["llama", "qwen3"])
@torch.inference_mode()
def test_half_precision_matches_torch_backend(architecture, dtype, tmp_path):
    tiny_model(architecture).save_pretrained(tmp_path)
    mlx_worker = MlxBackend(tmp_path, 0, 3, "auto", dtype)
    torch_worker = TorchBackend(tmp_path, 0, 3, "cpu", dtype)
    wire_dtype = getattr(torch, dtype)
    generator = torch.Generator().manual_seed(5)
    hidden = torch.randn(7, 64, generator=generator).to(wire_dtype)
    for start, end in ((0, 5), (5, 6), (6, 7)):
        actual = mlx_worker.forward(3, start, hidden[start:end], None)
        expected = torch_worker.forward(3, start, hidden[start:end], None)
        for a, e in zip(actual, expected):
            assert a.dtype == wire_dtype
            torch.testing.assert_close(a.float(), e.float(), atol=0.1, rtol=0.05)


def test_only_assigned_shards_are_loaded(tmp_path, monkeypatch):
    reference = tiny_model("llama")
    reference.config.to_json_file(tmp_path / "config.json")
    state = reference.state_dict()
    weight_map = {
        name: "assigned.safetensors"
        if name.startswith("model.layers.1.")
        else "other.safetensors"
        for name in state
    }
    for shard in set(weight_map.values()):
        save_file(
            {name: state[name] for name in state if weight_map[name] == shard},
            tmp_path / shard,
        )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    opened = []
    load = mx.load

    def track_load(file):
        opened.append(file)
        return load(file)

    monkeypatch.setattr(mx, "load", track_load)
    worker = MlxBackend(tmp_path, 1, 2, "auto", "auto")

    assert opened == [str(tmp_path / "assigned.safetensors")]
    q_proj = worker.model.layers[0].self_attn.q_proj.weight
    expected = state["model.layers.1.self_attn.q_proj.weight"]
    assert torch.equal(to_torch(q_proj, torch.float32), expected)


@pytest.mark.parametrize("bits", [4, 8])
def test_quantized_shard_loads_and_runs(tmp_path, bits):
    tiny_model("llama").save_pretrained(tmp_path)
    expected_worker = MlxBackend(tmp_path, 1, 3, "auto", "float16")
    nn.quantize(
        expected_worker.model,
        32,
        bits,
        class_predicate=lambda name, module: (
            isinstance(module, nn.Linear) and not name.endswith("down_proj")
        ),
    )
    params = dict(nn.utils.tree_flatten(expected_worker.model.parameters()))
    weights = {
        f"model.layers.{1 + int(name.split('.')[1])}.{name.split('.', 2)[2]}": value
        for name, value in params.items()
    }
    quantized = tmp_path / "quantized"
    quantized.mkdir()
    mx.save_safetensors(str(quantized / "model.safetensors"), weights)
    config = json.loads((tmp_path / "config.json").read_text())
    config["quantization"] = {"group_size": 32, "bits": bits}
    # The odd-sized intermediate projection stays in float16.
    config["quantization"]["model.layers.1.mlp.down_proj"] = False
    config["quantization"]["model.layers.2.mlp.down_proj"] = False
    (quantized / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError):
        TorchBackend(quantized, 1, 3, "cpu", "auto")

    worker = MlxBackend(quantized, 1, 3, "auto", "float16")
    assert isinstance(worker.model.layers[1].mlp.up_proj, nn.QuantizedLinear)
    assert isinstance(worker.model.layers[1].mlp.down_proj, nn.Linear)
    hidden = torch.randn(4, 64, generator=torch.Generator().manual_seed(9)).half()
    actual = worker.forward(1, 0, hidden, None)
    expected = expected_worker.forward(1, 0, hidden, None)
    for a, e in zip(actual, expected):
        assert torch.equal(a, e)


@torch.inference_mode()
def test_cache_clear_and_ping_forward_over_transport(tmp_path, monkeypatch):
    reference = tiny_model("qwen2")
    reference.save_pretrained(tmp_path)
    worker = MlxBackend(tmp_path, 0, 3, "auto", "float32")
    cleared = []
    clear_cache = mx.clear_cache

    def track_clear():
        cleared.append(True)
        clear_cache()

    monkeypatch.setattr(mlx_backend.mx, "clear_cache", track_clear)
    hidden = reference.model.embed_tokens(torch.tensor([1, 7, 13]))
    stop = Event()
    with (
        NPTransport(listen_addr="127.0.0.1:0", timeout=5) as host,
        NPTransport(
            next_device=host.bound_address_str, listen_addr="127.0.0.1:0", timeout=1
        ) as worker_transport,
        ThreadPoolExecutor(max_workers=1) as threads,
        NPTransport(next_device=worker_transport.bound_address_str, timeout=5) as up,
    ):
        running = threads.submit(
            serve, worker, worker_transport, forward_clear=False, stop=stop
        )
        try:
            up.ping(5)
            up.send_tensor(5, 0, hidden[:2])
            prefill = host.recv_tensor(5)
            up.send_tensor(5, 2, hidden[2:])
            decode = host.recv_tensor(5)
            up.send_clear_kv(5)
            up.ping(5)
        finally:
            stop.set()
            running.result(timeout=5)

    expected = reference.model(inputs_embeds=hidden[None]).last_hidden_state[0]
    torch.testing.assert_close(
        reference.model.norm(torch.cat([sum(prefill), sum(decode)])),
        expected,
        atol=1e-4,
        rtol=1e-4,
    )
    assert cleared
    with pytest.raises(ValueError, match="missing a prefix"):
        worker.forward(5, 3, hidden[2:], None)
