# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
from pathlib import Path
from typing import Any, Protocol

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


class LayerBackend:
    """Validates packets and tracks per-request KV caches for a layer slice."""

    hidden_size: int
    max_length: int

    def __init__(self) -> None:
        self._cache: dict[int, Any] = {}

    def _new_cache(self) -> Any:
        raise NotImplementedError

    def _forward(
        self, cache: Any, seq_pos: int, hidden: Tensor, residual: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """Run the layers on `[tokens, hidden]` CPU tensors in the wire dtype."""
        raise NotImplementedError

    def forward(
        self, req_id: int, seq_pos: int, hidden_states: Tensor, residual: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        shape = hidden_states.shape
        if (
            hidden_states.ndim not in (2, 3)
            or (hidden_states.ndim == 3 and shape[0] != 1)
            or shape[-1] != self.hidden_size
            or (residual is not None and residual.shape != shape)
        ):
            raise ValueError("Activation or residual shape does not match the model")
        tokens = shape[-2]
        end = seq_pos + tokens
        if not (tokens > 0 and 0 <= seq_pos < end <= self.max_length):
            raise ValueError("Token positions are outside the model context window")

        cache = self._cache.get(req_id)
        if cache is None:
            cache = self._new_cache()
        if seq_pos > cache.length:
            raise ValueError(f"KV cache for request {req_id} is missing a prefix")
        # An interrupted replay can only invalidate the overwritten suffix.
        cache.length = seq_pos
        if residual is not None:
            residual = residual.reshape(tokens, -1)
        outputs = self._forward(
            cache, seq_pos, hidden_states.reshape(tokens, -1), residual
        )
        hidden, residual = outputs
        result = (
            hidden.reshape(shape).contiguous(),
            residual.reshape(shape).contiguous(),
        )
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


class TorchBackend(LayerBackend):
    def __init__(self, path: Path, start: int, end: int, device: str, dtype: str):
        super().__init__()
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
        self.hidden_size = self.model.hidden_size
        self.max_length = self.model.max_length

    def _new_cache(self) -> RequestKV:
        return RequestKV(len(self.model.layers), self.max_length)

    @torch.inference_mode()
    def _forward(
        self, cache: RequestKV, seq_pos: int, hidden: Tensor, residual: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        device, dtype = self.model.device, self.model.dtype
        wire_dtype = hidden.dtype
        tokens = hidden.size(0)
        end = seq_pos + tokens
        hidden = hidden.to(device=device, dtype=dtype)
        if residual is not None:
            residual = residual.to(device=device, dtype=dtype)
        positions = torch.arange(seq_pos, end, device=device)
        rope = self.model.rope(positions)
        mask = None
        if seq_pos and tokens > 1:
            mask = torch.arange(end, device=device)[None, :] <= positions[:, None]
        for i, layer in enumerate(self.model.layers.values()):
            hidden, residual = layer(hidden, residual, rope, mask, cache, i, seq_pos)
        assert residual is not None
        return hidden.to("cpu", wire_dtype), residual.to("cpu", wire_dtype)
