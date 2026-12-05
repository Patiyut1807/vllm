# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .kv_cache import RequestKV


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size))
        self.eps = eps

    def _normalize(self, x: Tensor) -> Tensor:
        variance = x.square().mean(dim=-1, keepdim=True)
        return (x * torch.rsqrt(variance + self.eps)).to(
            self.weight.dtype
        ) * self.weight

    def forward(self, x: Tensor) -> Tensor:
        return self._normalize(x.float())

    def add(self, x: Tensor, residual: Tensor | None) -> tuple[Tensor, Tensor]:
        if residual is None:
            return self(x), x
        summed = x.float() + residual.float()
        return self._normalize(summed), summed.to(x.dtype)


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    rot, tail = x[..., : cos.size(-1) * 2], x[..., cos.size(-1) * 2 :]
    left, right = rot.float().chunk(2, dim=-1)
    rotated = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
    return torch.cat((rotated.to(x.dtype), tail), dim=-1)


class RotaryEmbedding:
    def __init__(self, head_dim: int, config: dict, device: torch.device):
        rope = config["rope_parameters"]
        theta = rope.get("rope_theta", config.get("rope_theta", 10000.0))
        partial = rope.get(
            "partial_rotary_factor", config.get("partial_rotary_factor", 1.0)
        )
        rotary_dim = int(head_dim * partial)
        if not 0 < rotary_dim <= head_dim or rotary_dim % 2:
            raise ValueError("RoPE requires a positive even rotary dimension")
        index = torch.arange(0, rotary_dim, 2, dtype=torch.float32)
        frequencies = theta ** (-index / rotary_dim)
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type == "llama3":
            factor = rope["factor"]
            original_max = rope["original_max_position_embeddings"]
            low = rope["low_freq_factor"]
            high = rope["high_freq_factor"]
            cycles = frequencies * (original_max / (2 * math.pi))
            if high == low:
                smooth = (cycles >= high).float()
            else:
                smooth = ((cycles - low) / (high - low)).clamp(0, 1)
            frequencies = frequencies * (smooth + (1.0 - smooth) / factor)
        elif rope_type != "default":
            raise ValueError(f"Unsupported RoPE type: {rope_type}")
        self.frequencies = frequencies.to(device)

    def __call__(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        phases = positions.float()[:, None] * self.frequencies
        return phases.cos()[None, ...], phases.sin()[None, ...]


class Attention(nn.Module):
    def __init__(self, config: dict, architecture: str):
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
            self.q_norm = RMSNorm(self.head_dim, config["rms_norm_eps"])
            self.k_norm = RMSNorm(self.head_dim, config["rms_norm_eps"])
        else:
            self.q_norm = self.k_norm = nn.Identity()

    def forward(
        self,
        x: Tensor,
        rope: tuple[Tensor, Tensor],
        mask: Tensor | None,
        cache: RequestKV,
        layer: int,
        start: int,
    ) -> Tensor:
        tokens = x.size(0)
        q = self.q_proj(x).view(tokens, self.num_heads, self.head_dim).transpose(0, 1)
        k = (
            self.k_proj(x)
            .view(tokens, self.num_kv_heads, self.head_dim)
            .transpose(0, 1)
        )
        v = (
            self.v_proj(x)
            .view(tokens, self.num_kv_heads, self.head_dim)
            .transpose(0, 1)
        )
        q = _rotate(self.q_norm(q), *rope)
        k = _rotate(self.k_norm(k), *rope)
        k, v = cache.write(layer, start, k, v)
        q = q.reshape(self.num_kv_heads, -1, tokens, self.head_dim)
        output = F.scaled_dot_product_attention(
            q,
            k[:, None],
            v[:, None],
            attn_mask=mask,
            is_causal=start == 0 and tokens > 1,
        )
        return self.o_proj(
            output.reshape(self.num_heads, tokens, -1).transpose(0, 1).flatten(1)
        )


class MLP(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        hidden, intermediate = config["hidden_size"], config["intermediate_size"]
        bias = config.get("mlp_bias", False)
        self.gate_proj = nn.Linear(hidden, intermediate, bias=bias)
        self.up_proj = nn.Linear(hidden, intermediate, bias=bias)
        self.down_proj = nn.Linear(intermediate, hidden, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config: dict, architecture: str):
        super().__init__()
        self.self_attn = Attention(config, architecture)
        self.mlp = MLP(config)
        size, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = RMSNorm(size, eps)
        self.post_attention_layernorm = RMSNorm(size, eps)

    def forward(
        self,
        hidden: Tensor,
        residual: Tensor | None,
        rope: tuple[Tensor, Tensor],
        mask: Tensor | None,
        cache: RequestKV,
        layer: int,
        start: int,
    ) -> tuple[Tensor, Tensor]:
        hidden, residual = self.input_layernorm.add(hidden, residual)
        hidden = self.self_attn(hidden, rope, mask, cache, layer, start)
        hidden, residual = self.post_attention_layernorm.add(hidden, residual)
        return self.mlp(hidden), residual
