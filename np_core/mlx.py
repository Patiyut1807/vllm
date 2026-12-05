# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional conversions between MLX arrays and NP wire tensors."""

import mlx.core as mx
import numpy as np
import torch
from torch import Tensor

MX_DTYPES = {
    torch.float16: mx.float16,
    torch.bfloat16: mx.bfloat16,
    torch.float32: mx.float32,
}
TORCH_DTYPES = {mlx_dtype: dtype for dtype, mlx_dtype in MX_DTYPES.items()}


def to_mlx(tensor: Tensor) -> mx.array:
    if tensor.dtype == torch.bfloat16:
        return mx.array(tensor.view(torch.int16).numpy()).view(mx.bfloat16)
    return mx.array(tensor.numpy())


def to_torch(array: mx.array, dtype: torch.dtype | None = None) -> Tensor:
    if dtype is None:
        dtype = TORCH_DTYPES.get(array.dtype)
        if dtype is None:
            raise ValueError(f"Unsupported NP MLX dtype: {array.dtype}")
    array = array.astype(MX_DTYPES[dtype])
    if dtype == torch.bfloat16:
        return torch.from_numpy(np.array(array.view(mx.int16))).view(dtype)
    return torch.from_numpy(np.array(array))
