# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from torch import Tensor


class RequestKV:
    """Local KV buffers for one request, indexed by local decoder layer."""

    def __init__(self, num_layers: int, max_length: int):
        self.length = 0
        self.max_length = max_length
        self._layers: list[tuple[Tensor, Tensor] | None] = [None] * num_layers

    def write(
        self, layer: int, start: int, key: Tensor, value: Tensor
    ) -> tuple[Tensor, Tensor]:
        end = start + key.size(-2)
        previous = self._layers[layer]
        capacity = 0 if previous is None else previous[0].size(-2)
        if capacity < end:
            new_capacity = min(self.max_length, max(end, 2 * capacity))
            shape = (key.size(0), new_capacity, key.size(-1))
            keys = key.new_empty(shape)
            values = value.new_empty(shape)
            if previous is not None and start:
                keys[:, :start].copy_(previous[0][:, :start])
                values[:, :start].copy_(previous[1][:, :start])
            self._layers[layer] = (keys, values)
        else:
            assert previous is not None
            keys, values = previous

        keys[:, start:end].copy_(key)
        values[:, start:end].copy_(value)
        return keys[:, :end], values[:, :end]
