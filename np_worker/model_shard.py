# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import logging
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn

from .decoder import DecoderLayer, RotaryEmbedding

logger = logging.getLogger(__name__)
DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
ARCHITECTURES = {"LlamaForCausalLM", "Qwen2ForCausalLM", "Qwen3ForCausalLM"}


def load_config(path: Path, start: int, end: int) -> tuple[dict, str]:
    """Read and validate `config.json` for decoder layers `[start, end)`."""
    config = json.loads((path / "config.json").read_text())
    config["rope_parameters"] = (
        config.get("rope_parameters") or config.get("rope_scaling") or {}
    )
    architecture = next(
        (name for name in config.get("architectures", []) if name in ARCHITECTURES),
        None,
    )
    if architecture is None:
        raise ValueError(f"Unsupported architectures: {config.get('architectures')}")
    if not 0 <= start < end <= config["num_hidden_layers"]:
        raise ValueError(
            f"Layer slice {start}:{end} is outside 0:{config['num_hidden_layers']}"
        )
    if config.get("hidden_act", "silu") != "silu":
        raise ValueError("The worker requires a SiLU MLP")
    if "sliding_attention" in (config.get("layer_types") or [])[start:end] or (
        not config.get("layer_types")
        and config.get("use_sliding_window")
        and end > config.get("max_window_layers", 0)
    ):
        raise ValueError("Sliding-window layers are unsupported")
    return config, architecture


def shard_files(path: Path, names: Iterable[str]) -> dict[str, list[str]]:
    """Group checkpoint tensor names by the safetensors file that holds them."""
    index = path / "model.safetensors.index.json"
    shards: dict[str, list[str]] = defaultdict(list)
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
        for name in names:
            if name not in weight_map:
                raise ValueError(f"Checkpoint is missing {name}")
            shards[weight_map[name]].append(name)
    else:
        shards["model.safetensors"] = list(names)
    for filename in shards:
        # HF snapshots may symlink these shard basenames to the local blob cache.
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"Invalid safetensors shard filename: {filename!r}")
    return shards


def _read_weights(
    path: Path, expected: dict[str, torch.Size]
) -> Iterator[tuple[str, Tensor]]:
    for filename, names in shard_files(path, expected).items():
        with safe_open(path / filename, framework="pt", device="cpu") as shard:
            keys = set(shard.keys())
            for name in names:
                if name not in keys:
                    raise ValueError(f"Checkpoint is missing {name} in {filename}")
                if tuple(shard.get_slice(name).get_shape()) != expected[name]:
                    raise ValueError(f"Unexpected tensor shape for {name}")
                tensor = shard.get_tensor(name)
                if tensor.dtype not in DTYPES.values():
                    raise ValueError(
                        f"Unsupported weight dtype for {name}: {tensor.dtype}"
                    )
                yield name, tensor


def _compute_dtype(device: torch.device, dtype: torch.dtype) -> torch.dtype:
    if device.type == "mps" and dtype == torch.bfloat16:
        try:
            x = torch.ones((1, 1, 2, 32), dtype=dtype, device=device)
            torch.nn.functional.scaled_dot_product_attention(x, x, x)
            torch.mps.synchronize()
        except (RuntimeError, TypeError):
            logger.warning("MPS bfloat16 is unavailable. Using float16 compute.")
            return torch.float16
    return dtype


class ModelShard:
    def __init__(
        self, path: Path, start: int, end: int, device: torch.device, dtype: str
    ):
        config, architecture = load_config(path, start, end)
        if config.get("quantization_config") or config.get("quantization"):
            raise ValueError("The torch worker requires an unquantized checkpoint")

        with torch.device("meta"):
            self.layers = nn.ModuleDict(
                {str(i): DecoderLayer(config, architecture) for i in range(start, end)}
            )
        expected = {
            f"model.layers.{name}": parameter.shape
            for name, parameter in self.layers.named_parameters()
        }
        configured_dtype = config.get("dtype") or config.get("torch_dtype")
        compute_dtype = (
            DTYPES.get(configured_dtype) if dtype == "auto" else DTYPES[dtype]
        )
        if compute_dtype is not None:
            compute_dtype = _compute_dtype(device, compute_dtype)
        weights = {}
        for name, tensor in _read_weights(path, expected):
            if compute_dtype is None:
                compute_dtype = _compute_dtype(device, tensor.dtype)
            weights[name.removeprefix("model.layers.")] = tensor.to(
                device=device, dtype=compute_dtype
            )
        assert compute_dtype is not None
        self.layers.load_state_dict(weights, assign=True)
        self.layers.eval().requires_grad_(False)

        self.device = device
        self.dtype = compute_dtype
        self.hidden_size = config["hidden_size"]
        self.max_length = config["max_position_embeddings"]
        first_layer = self.layers[str(start)]
        self.rope = RotaryEmbedding(first_layer.self_attn.head_dim, config, device)
