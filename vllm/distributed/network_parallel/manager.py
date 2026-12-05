# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runner-side Network Parallelism lifecycle & KV cache cleanup manager."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from np_core.protocol import NPError, hash_req_id
from np_core.transport import NPTransport, TransportError
from vllm.distributed.network_parallel.context import (
    NPContextBinding,
    NPForwardContext,
)
from vllm.distributed.parallel_state import (
    get_pp_group,
    get_tp_group,
    model_parallel_is_initialized,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config.network_parallel import NetworkParallelConfig
    from vllm.config.vllm import VllmConfig

logger = init_logger(__name__)

_ACTIVE_NP_MANAGER: NPManager | None = None


def resolve_np_rank_roles(
    tp_group: Any | None = None,
    pp_group: Any | None = None,
) -> tuple[Any | None, Any | None, bool, int, int, bool]:
    """Resolve TP/PP groups and whether this rank owns NP TCP I/O.

    Returns `(tp, pp, is_last_pp_rank, tp_world_size, tp_rank, is_io_rank)`.
    """
    if tp_group is None and model_parallel_is_initialized():
        tp_group = get_tp_group()
    if pp_group is None and model_parallel_is_initialized():
        pp_group = get_pp_group()

    is_last_pp_rank = True if pp_group is None else bool(pp_group.is_last_rank)
    tp_world_size = 1 if tp_group is None else int(tp_group.world_size)
    tp_rank = 0 if tp_group is None else int(tp_group.rank_in_group)
    is_io_rank = is_last_pp_rank and tp_rank == 0
    return tp_group, pp_group, is_last_pp_rank, tp_world_size, tp_rank, is_io_rank


class NPManager:
    """Platform-agnostic Host lifecycle manager for Network Parallelism.

    Owns the persistent `NPTransport` on the I/O rank (`is_last_pp_rank` and
    `tp_rank == 0`), propagates active request context into forward passes,
    dispatches `Clear KV Cache` (`0x02`) packets on request finish/abort/
    preemption, and closes sockets cleanly on shutdown.
    """

    def __init__(
        self,
        np_config: NetworkParallelConfig,
        *,
        transport: NPTransport | None = None,
        check_health: bool = False,
        tp_group: Any | None = None,
        pp_group: Any | None = None,
    ) -> None:
        if not np_config.np_enable:
            raise ValueError("NPManager requires np_config.np_enable=True")
        assert np_config.next_device is not None
        assert np_config.host_device is not None

        self.next_device: str = np_config.next_device
        self.host_device: str = np_config.host_device

        (
            _,
            _,
            self.is_last_pp_rank,
            _,
            self.tp_rank,
            self.is_io_rank,
        ) = resolve_np_rank_roles(tp_group=tp_group, pp_group=pp_group)

        self._closed: bool = False
        self._owns_transport: bool = False
        self.transport: NPTransport | None = None

        if transport is not None:
            self.transport = transport
        elif self.is_io_rank:
            self.transport = NPTransport(
                next_device=self.next_device,
                listen_addr=self.host_device,
            )
            self._owns_transport = True

        if check_health:
            self.check_health()

    def check_health(self) -> float | None:
        """Send a Ping (`0x03`) health check to `next_device` on the I/O rank.

        Returns RTT in seconds on the I/O rank, or `None` on non-I/O ranks.
        """
        if not self.is_io_rank or self.transport is None:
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

    def bind_forward_context(
        self,
        req_ids: Sequence[str | int],
        is_dummy_run: bool = False,
    ) -> NPContextBinding:
        """Validate the single-request invariant and bind NP forward context."""
        if is_dummy_run or len(req_ids) == 0:
            ctx = NPForwardContext(req_id=None, is_dummy_run=True)
        else:
            if len(req_ids) > 1:
                raise RuntimeError(
                    "Network Parallelism supports at most 1 concurrent "
                    f"request per step, got {len(req_ids)} requests: "
                    f"{list(req_ids)}."
                )
            ctx = NPForwardContext(
                req_id=hash_req_id(req_ids[0]),
                is_dummy_run=False,
            )
        return NPContextBinding(ctx)

    def on_requests_finished(self, finished_req_ids: Iterable[str | int]) -> None:
        """Send `Clear KV Cache` (`0x02`) to `next_device` for finished,
        aborted, or preempted requests on the owning rank."""
        if not self.is_io_rank or self.transport is None or self._closed:
            return
        seen: set[int] = set()
        for req_id in finished_req_ids:
            hashed = hash_req_id(req_id)
            if hashed in seen:
                continue
            seen.add(hashed)
            try:
                self.transport.send_clear_kv(hashed)
            except TransportError as exc:
                logger.warning(
                    "Failed to send Clear KV Cache (0x02) for req_id=%r "
                    "(hash=%d) to %s: %s",
                    req_id,
                    hashed,
                    self.next_device,
                    exc,
                )

    def shutdown(self) -> None:
        """Close owned TCP sockets and clear the active manager reference."""
        global _ACTIVE_NP_MANAGER
        if self._closed:
            return
        self._closed = True
        if self._owns_transport and self.transport is not None:
            self.transport.close()
        self.transport = None
        if _ACTIVE_NP_MANAGER is self:
            _ACTIVE_NP_MANAGER = None


def get_np_manager() -> NPManager | None:
    """Return the active process-local `NPManager`, if any."""
    return _ACTIVE_NP_MANAGER


def set_np_manager(manager: NPManager | None) -> None:
    """Set or clear the active process-local `NPManager`."""
    global _ACTIVE_NP_MANAGER
    _ACTIVE_NP_MANAGER = manager


def maybe_build_np_manager(
    vllm_config: VllmConfig,
    *,
    check_health: bool = False,
) -> NPManager | None:
    """Create and register an `NPManager` when NP is enabled, else `None`."""
    np_config = vllm_config.parallel_config.network_parallel_config
    if not np_config.np_enable:
        return None
    manager = NPManager(np_config, check_health=check_health)
    set_np_manager(manager)
    return manager


def ensure_np_shutdown() -> None:
    """Shut down and clear the active `NPManager`, if initialized."""
    global _ACTIVE_NP_MANAGER
    if _ACTIVE_NP_MANAGER is not None:
        _ACTIVE_NP_MANAGER.shutdown()
        _ACTIVE_NP_MANAGER = None
