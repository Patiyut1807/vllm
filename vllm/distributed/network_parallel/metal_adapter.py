# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Activation exchange for external MLX model runners."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.distributed.network_parallel.context import get_np_forward_context

if TYPE_CHECKING:
    import mlx.core as mx

    from vllm.distributed.network_parallel.stage import NetworkParallelStage


def forward_mlx(
    stage: NetworkParallelStage,
    hidden_states: mx.array,
    residual: mx.array | None,
    seq_pos: int,
) -> tuple[mx.array, mx.array | None]:
    """Exchange MLX activations before final normalization on an NP host."""
    context = get_np_forward_context()
    if context is None or context.is_dummy_run or context.req_id is None:
        return hidden_states, residual

    from np_core.mlx import to_mlx, to_torch

    hidden, residual_tensor = stage(
        to_torch(hidden_states),
        None if residual is None else to_torch(residual),
        torch.tensor([seq_pos], dtype=torch.int64, device="cpu"),
    )
    return to_mlx(hidden), None if residual_tensor is None else to_mlx(residual_tensor)
