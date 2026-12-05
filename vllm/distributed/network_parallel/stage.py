# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side `NetworkParallelStage` nn.Module for Loopback Proxy execution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from np_core.protocol import NPError
from np_core.transport import NPTransport
from vllm.distributed.network_parallel.context import get_np_forward_context
from vllm.distributed.network_parallel.manager import (
    get_np_manager,
    resolve_np_rank_roles,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config.vllm import VllmConfig

logger = init_logger(__name__)


class NetworkParallelStage(nn.Module):
    """Parameter-free module injected after the Host's final local layer.

    Streams `(hidden_states, residual)` over TCP to `next_device`, receives
    processed activations back on `host_device`, and restores `(device, dtype)`
    (broadcasting across TP ranks when `tp_world_size > 1`).
    """

    def __init__(
        self,
        next_device: str,
        host_device: str,
        *,
        transport: NPTransport | None = None,
        check_health: bool = False,
        tp_group: Any | None = None,
        pp_group: Any | None = None,
    ) -> None:
        super().__init__()
        self.next_device = next_device
        self.host_device = host_device
        self._explicit_tp_group = tp_group
        self._explicit_pp_group = pp_group

        _, _, is_last_pp_rank, _, _, is_io_rank = resolve_np_rank_roles(
            tp_group=tp_group, pp_group=pp_group
        )
        self._owns_transport = False
        self.transport: NPTransport | None = None

        if transport is not None:
            self.transport = transport
        elif is_io_rank:
            self.transport = NPTransport(
                next_device=next_device,
                listen_addr=host_device,
            )
            self._owns_transport = True

        if check_health and is_last_pp_rank:
            self.check_health()

    def check_health(self) -> float | None:
        """Send a Ping (`0x03`) to `next_device` on the I/O rank."""
        _, _, _, _, _, is_io_rank = resolve_np_rank_roles(
            tp_group=self._explicit_tp_group,
            pp_group=self._explicit_pp_group,
        )
        if not is_io_rank or self.transport is None:
            return None
        try:
            rtt = self.transport.ping()
        except (NPError, OSError) as exc:
            raise RuntimeError(
                "Network Parallelism startup health check failed: remote "
                f"worker at {self.next_device} is unreachable ({exc}). "
                "Verify np_worker is running and reachable."
            ) from exc
        logger.info(
            "Network Parallelism worker %s healthy (ping RTT=%.2f ms)",
            self.next_device,
            rtt * 1000.0,
        )
        return rtt

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        (
            tp_group,
            _,
            is_last_pp_rank,
            tp_world_size,
            _,
            is_io_rank,
        ) = resolve_np_rank_roles(
            tp_group=self._explicit_tp_group,
            pp_group=self._explicit_pp_group,
        )

        # Earlier PP stages never invoke remote NP hops.
        if not is_last_pp_rank:
            return hidden_states, residual

        # Bypass TCP I/O during profiling, warmup, and dummy runs.
        ctx = get_np_forward_context()
        if ctx is None or ctx.is_dummy_run or ctx.req_id is None:
            return hidden_states, residual

        orig_device = hidden_states.device
        orig_dtype = hidden_states.dtype
        orig_ndim = hidden_states.ndim
        has_residual = residual is not None

        out_h: torch.Tensor
        out_r: torch.Tensor | None

        if is_io_rank:
            if self.transport is None:
                raise RuntimeError(
                    "NetworkParallelStage has no transport on the I/O rank."
                )
            start_pos = (
                int(positions.reshape(-1)[0].item()) if positions.numel() > 0 else 0
            )
            h_cpu = hidden_states.detach().to(device="cpu").contiguous()
            r_cpu = (
                residual.detach().to(device="cpu").contiguous()
                if residual is not None
                else None
            )
            self.transport.send_tensor(ctx.req_id, start_pos, h_cpu, r_cpu)
            out_h_cpu, out_r_cpu = self.transport.recv_tensor(
                ctx.req_id, dtype=orig_dtype, ndim=orig_ndim
            )
            if has_residual and out_r_cpu is None:
                raise RuntimeError(
                    "Remote NP worker dropped residual tensor; expected "
                    "(hidden_states, residual) pair."
                )
            out_h = out_h_cpu.to(device=orig_device, dtype=orig_dtype)
            out_r = (
                out_r_cpu.to(device=orig_device, dtype=orig_dtype)
                if out_r_cpu is not None
                else None
            )
        else:
            out_h = torch.empty_like(hidden_states)
            out_r = torch.empty_like(residual) if residual is not None else None

        if tp_world_size > 1:
            assert tp_group is not None
            out_h = tp_group.broadcast(out_h, src=0)
            if has_residual:
                assert out_r is not None
                out_r = tp_group.broadcast(out_r, src=0)
            else:
                has_out_r = bool(
                    tp_group.broadcast_object(
                        out_r is not None if is_io_rank else None, src=0
                    )
                )
                if has_out_r:
                    if out_r is None:
                        out_r = torch.empty_like(hidden_states)
                    out_r = tp_group.broadcast(out_r, src=0)

        return out_h, out_r

    def close(self) -> None:
        """Close the transport if owned by this stage."""
        if self._owns_transport and self.transport is not None:
            self.transport.close()
            self.transport = None


def maybe_build_np_stage(
    vllm_config: VllmConfig,
    num_hidden_layers: int | None = None,
    *,
    check_health: bool = False,
) -> NetworkParallelStage | None:
    """Build a `NetworkParallelStage` for the last PP rank when NP is enabled.

    Reuses the active `NPManager`'s transport when present so forward traffic
    and `Clear KV Cache` control packets share one persistent TCP connection.
    """
    np_config = vllm_config.parallel_config.network_parallel_config
    if not np_config.np_enable:
        return None
    if (
        num_hidden_layers is not None
        and vllm_config.model_config is not None
        and num_hidden_layers != vllm_config.model_config.get_total_num_hidden_layers()
    ):
        return None

    _, _, is_last_pp_rank, _, _, _ = resolve_np_rank_roles()
    if not is_last_pp_rank:
        return None

    assert np_config.next_device is not None
    assert np_config.host_device is not None

    manager = get_np_manager()
    shared_transport = (
        manager.transport
        if (
            manager is not None
            and not manager._closed
            and manager.next_device == np_config.next_device
            and manager.host_device == np_config.host_device
        )
        else None
    )
    return NetworkParallelStage(
        next_device=np_config.next_device,
        host_device=np_config.host_device,
        transport=shared_transport,
        check_health=check_health,
    )
