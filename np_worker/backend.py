# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor

from .kv_cache import RequestKV
from .model_shard import ModelShard

logger = logging.getLogger(__name__)


class WorkerBackend(Protocol):
    """A worker accepts and returns CPU tensors in the packet's wire dtype."""

    def forward(
        self, req_id: int, seq_pos: int, hidden_states: Tensor, residual: Tensor | None
    ) -> tuple[Tensor, Tensor]: ...

    def clear_kv(self, req_id: int) -> None: ...


class TorchBackend:
    def __init__(self, path: Path, start: int, end: int, device: str, dtype: str):
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        if (device == "cuda" and not torch.cuda.is_available()) or (
            device == "mps" and not torch.backends.mps.is_available()
        ):
            raise ValueError(f"Requested device {device} is unavailable")
        self.model = ModelShard(path, start, end, torch.device(device), dtype)
        self._cache: dict[int, RequestKV] = {}

    @torch.inference_mode()
    def forward(
        self, req_id: int, seq_pos: int, hidden_states: Tensor, residual: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        shape = hidden_states.shape
        if (
            hidden_states.ndim not in (2, 3)
            or (hidden_states.ndim == 3 and shape[0] != 1)
            or shape[-1] != self.model.hidden_size
            or (residual is not None and residual.shape != shape)
        ):
            raise ValueError("Activation or residual shape does not match the model")
        tokens = shape[-2]
        end = seq_pos + tokens
        if not (tokens > 0 and 0 <= seq_pos < end <= self.model.max_length):
            raise ValueError("Token positions are outside the model context window")

        cache = self._cache.get(req_id)
        if cache is None:
            cache = RequestKV(len(self.model.layers), self.model.max_length)
        if seq_pos > cache.length:
            raise ValueError(f"KV cache for request {req_id} is missing a prefix")
        # An interrupted replay can only invalidate the overwritten suffix.
        cache.length = seq_pos
        device, dtype = self.model.device, self.model.dtype
        wire_dtype = hidden_states.dtype
        hidden = hidden_states.reshape(tokens, -1).to(device=device, dtype=dtype)
        if residual is not None:
            residual = residual.reshape(tokens, -1).to(device=device, dtype=dtype)
        positions = torch.arange(seq_pos, end, device=device)
        rope = self.model.rope(positions)
        mask = None
        if seq_pos and tokens > 1:
            mask = torch.arange(end, device=device)[None, :] <= positions[:, None]
        for i, layer in enumerate(self.model.layers.values()):
            hidden, residual = layer(hidden, residual, rope, mask, cache, i, seq_pos)

        def to_wire(tensor: Tensor) -> Tensor:
            return tensor.to(device="cpu", dtype=wire_dtype).reshape(shape).contiguous()

        assert residual is not None
        result = to_wire(hidden), to_wire(residual)
        cache.length = end
        self._cache[req_id] = cache
        return result

    def clear_kv(self, req_id: int) -> None:
        cache = self._cache.pop(req_id, None)
        logger.debug(
            "Cleared KV request %d: removed=%s, active_requests=%d",
            req_id,
            cache is not None,
            len(self._cache),
        )
