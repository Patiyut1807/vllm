# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apple MLX backend running a decoder layer slice in unified memory."""

import logging
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError as exc:
    raise RuntimeError(
        "--backend mlx requires Apple MLX. Install it on an Apple Silicon Mac "
        "with `uv pip install mlx`."
    ) from exc

from .backend import LayerBackend
from .decoder import RotaryEmbedding
from .model_shard import load_config, shard_files

logger = logging.getLogger(__name__)
MX_DTYPES = {
    torch.float16: mx.float16,
    torch.bfloat16: mx.bfloat16,
    torch.float32: mx.float32,
}
DTYPES = {str(t).removeprefix("torch."): m for t, m in MX_DTYPES.items()}


def to_mlx(tensor: Tensor) -> mx.array:
    if tensor.dtype == torch.bfloat16:
        return mx.array(tensor.view(torch.int16).numpy()).view(mx.bfloat16)
    return mx.array(tensor.numpy())


def to_torch(array: mx.array, dtype: torch.dtype) -> Tensor:
    array = array.astype(MX_DTYPES[dtype])
    if dtype == torch.bfloat16:
        return torch.from_numpy(np.array(array.view(mx.int16))).view(dtype)
    return torch.from_numpy(np.array(array))


class RMSNorm(nn.RMSNorm):
    def add(self, x: mx.array, residual: mx.array | None) -> tuple[mx.array, mx.array]:
        if residual is None:
            return self(x), x
        summed = x.astype(mx.float32) + residual.astype(mx.float32)
        return self(summed).astype(x.dtype), summed.astype(x.dtype)


class RequestKV:
    """Local KV buffers for one request, indexed by local decoder layer."""

    def __init__(self, num_layers: int, max_length: int):
        self.length = 0
        self.max_length = max_length
        self.layers: list[tuple[mx.array, mx.array] | None] = [None] * num_layers

    def write(
        self, layer: int, start: int, key: mx.array, value: mx.array
    ) -> tuple[mx.array, mx.array]:
        end = start + key.shape[2]
        previous = self.layers[layer]
        capacity = 0 if previous is None else previous[0].shape[2]
        if capacity < end:
            new_capacity = min(self.max_length, max(end, 2 * capacity))
            shape = (*key.shape[:2], new_capacity, key.shape[3])
            keys, values = mx.zeros(shape, key.dtype), mx.zeros(shape, value.dtype)
            if previous is not None and start:
                keys[:, :, :start] = previous[0][:, :, :start]
                values[:, :, :start] = previous[1][:, :, :start]
        else:
            assert previous is not None
            keys, values = previous
        keys[:, :, start:end] = key
        values[:, :, start:end] = value
        self.layers[layer] = keys, values
        return keys[:, :, :end], values[:, :, :end]


class Attention(nn.Module):
    def __init__(self, config: dict, architecture: str, rope: RotaryEmbedding):
        super().__init__()
        hidden_size = config["hidden_size"]
        self.num_heads = config["num_attention_heads"]
        self.num_kv_heads = config.get("num_key_value_heads") or self.num_heads
        self.head_dim = config.get("head_dim") or hidden_size // self.num_heads
        if self.num_heads % self.num_kv_heads:
            raise ValueError("Attention heads must be divisible by KV heads")
        kv_size = self.num_kv_heads * self.head_dim
        q_size = self.num_heads * self.head_dim
        bias = config.get("attention_bias", False)
        qkv_bias = architecture == "Qwen2ForCausalLM" or config.get("qkv_bias", bias)
        self.q_proj = nn.Linear(hidden_size, q_size, bias=qkv_bias)
        self.k_proj = nn.Linear(hidden_size, kv_size, bias=qkv_bias)
        self.v_proj = nn.Linear(hidden_size, kv_size, bias=qkv_bias)
        self.o_proj = nn.Linear(
            q_size, hidden_size, bias=architecture == "LlamaForCausalLM" and bias
        )
        if architecture == "Qwen3ForCausalLM" and config.get("qk_norm", True):
            self.q_norm = nn.RMSNorm(self.head_dim, config["rms_norm_eps"])
            self.k_norm = nn.RMSNorm(self.head_dim, config["rms_norm_eps"])
        else:
            self.q_norm = self.k_norm = nn.Identity()
        # mx.fast.rope takes wavelengths over 2*pi, the inverse of frequencies.
        self._wavelengths = mx.array((1 / rope.frequencies).numpy())

    def _rope(self, x: mx.array, offset: int) -> mx.array:
        dims = 2 * self._wavelengths.size
        return mx.fast.rope(
            x,
            dims,
            traditional=False,
            base=None,
            scale=1.0,
            offset=offset,
            freqs=self._wavelengths,
        )

    def __call__(
        self, x: mx.array, cache: RequestKV, layer: int, start: int
    ) -> mx.array:
        tokens = x.shape[0]

        def heads(t: mx.array, count: int) -> mx.array:
            return t.reshape(1, tokens, count, self.head_dim).transpose(0, 2, 1, 3)

        q = self._rope(self.q_norm(heads(self.q_proj(x), self.num_heads)), start)
        k = self._rope(self.k_norm(heads(self.k_proj(x), self.num_kv_heads)), start)
        v = heads(self.v_proj(x), self.num_kv_heads)
        k, v = cache.write(layer, start, k, v)
        output = mx.fast.scaled_dot_product_attention(
            q,
            k,
            v,
            scale=self.head_dim**-0.5,
            mask="causal" if tokens > 1 else None,
        )
        return self.o_proj(output.transpose(0, 2, 1, 3).reshape(tokens, -1))


class MLP(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        hidden, intermediate = config["hidden_size"], config["intermediate_size"]
        bias = config.get("mlp_bias", False)
        self.gate_proj = nn.Linear(hidden, intermediate, bias=bias)
        self.up_proj = nn.Linear(hidden, intermediate, bias=bias)
        self.down_proj = nn.Linear(intermediate, hidden, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config: dict, architecture: str, rope: RotaryEmbedding):
        super().__init__()
        self.self_attn = Attention(config, architecture, rope)
        self.mlp = MLP(config)
        size, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = RMSNorm(size, eps)
        self.post_attention_layernorm = RMSNorm(size, eps)

    def __call__(
        self,
        hidden: mx.array,
        residual: mx.array | None,
        cache: RequestKV,
        layer: int,
        start: int,
    ) -> tuple[mx.array, mx.array]:
        hidden, residual = self.input_layernorm.add(hidden, residual)
        hidden = self.self_attn(hidden, cache, layer, start)
        hidden, residual = self.post_attention_layernorm.add(hidden, residual)
        return self.mlp(hidden), residual


class Shard(nn.Module):
    def __init__(self, layers: list[DecoderLayer]):
        super().__init__()
        self.layers = layers


class MlxBackend(LayerBackend):
    def __init__(self, path: Path, start: int, end: int, device: str, dtype: str):
        super().__init__()
        if device == "cuda":
            raise ValueError("The MLX backend runs on Apple Silicon or the CPU")
        if device == "cpu":
            mx.set_default_device(mx.cpu)
        elif not mx.metal.is_available():
            logger.warning("Metal is unavailable. MLX computes on the CPU.")
        config, architecture = load_config(path, start, end)
        rope = RotaryEmbedding(
            config.get("head_dim")
            or config["hidden_size"] // config["num_attention_heads"],
            config,
            torch.device("cpu"),
        )
        self.model = Shard(
            [DecoderLayer(config, architecture, rope) for _ in range(start, end)]
        )

        def checkpoint_name(name: str) -> str:
            index, rest = name.removeprefix("layers.").split(".", 1)
            return f"model.layers.{start + int(index)}.{rest}"

        if quantization := config.get("quantization"):
            # mlx_lm stores per-module overrides (parameters or False) by path.
            nn.quantize(
                self.model,
                quantization["group_size"],
                quantization["bits"],
                mode=quantization.get("mode", "affine"),
                class_predicate=lambda name, module: (
                    isinstance(module, nn.Linear)
                    and quantization.get(checkpoint_name(name), True)
                ),
            )
        elif config.get("quantization_config"):
            raise ValueError("The MLX worker requires an MLX-quantized checkpoint")

        names = {
            checkpoint_name(name): name
            for name, _ in nn.utils.tree_flatten(self.model.parameters())
        }
        weights = []
        for filename, shard_names in shard_files(path, names).items():
            shard = mx.load(str(path / filename))
            for name in shard_names:
                if name not in shard:
                    raise ValueError(f"Checkpoint is missing {name} in {filename}")
                weights.append((names[name], shard[name]))
            del shard
        self.model.load_weights(weights, strict=True)

        if dtype == "auto":
            dtype = config.get("dtype") or config.get("torch_dtype")
        self.dtype = DTYPES.get(dtype) or next(
            w.dtype for _, w in weights if mx.issubdtype(w.dtype, mx.floating)
        )
        self.model.set_dtype(self.dtype)
        mx.eval(self.model.parameters())
        self.hidden_size = config["hidden_size"]
        self.max_length = config["max_position_embeddings"]

    def _new_cache(self) -> RequestKV:
        return RequestKV(len(self.model.layers), self.max_length)

    def _forward(
        self, cache: RequestKV, seq_pos: int, hidden: Tensor, residual: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        wire_dtype = hidden.dtype
        h = to_mlx(hidden).astype(self.dtype)
        r = None if residual is None else to_mlx(residual).astype(self.dtype)
        for i, layer in enumerate(self.model.layers):
            h, r = layer(h, r, cache, i, seq_pos)
        assert r is not None
        # MLX is lazy: evaluate outputs and cache before serializing.
        mx.eval(h, r, [kv for kv in cache.layers if kv is not None])
        return to_torch(h, wire_dtype), to_torch(r, wire_dtype)

    def clear_kv(self, req_id: int) -> None:
        super().clear_kv(req_id)
        mx.clear_cache()
