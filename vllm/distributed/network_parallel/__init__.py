# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side Network Parallelism (NP) runtime, stage hook, and lifecycle."""

from vllm.distributed.network_parallel.context import (
    NP_FORWARD_CONTEXT_KEY,
    NPContextBinding,
    NPForwardContext,
    get_np_forward_context,
    set_np_forward_context,
)
from vllm.distributed.network_parallel.manager import (
    NPManager,
    ensure_np_shutdown,
    get_np_manager,
    maybe_build_np_manager,
    set_np_manager,
)
from vllm.distributed.network_parallel.stage import (
    NetworkParallelStage,
    maybe_build_np_stage,
)

__all__ = [
    "NP_FORWARD_CONTEXT_KEY",
    "NPContextBinding",
    "NPForwardContext",
    "NPManager",
    "NetworkParallelStage",
    "ensure_np_shutdown",
    "get_np_forward_context",
    "get_np_manager",
    "maybe_build_np_manager",
    "maybe_build_np_stage",
    "set_np_forward_context",
    "set_np_manager",
]
