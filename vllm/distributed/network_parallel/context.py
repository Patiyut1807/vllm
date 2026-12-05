# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execution context propagation for Network Parallelism (NP)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from np_core.protocol import hash_req_id
from vllm.forward_context import get_forward_context, is_forward_context_available

NP_FORWARD_CONTEXT_KEY: str = "np_forward_context"
_SENTINEL = object()

_np_forward_context: NPForwardContext | None = None


@dataclass(frozen=True, slots=True)
class NPForwardContext:
    """Per-step request metadata consumed by `NetworkParallelStage`."""

    req_id: int | None
    is_dummy_run: bool = False


def get_np_forward_context() -> NPForwardContext | None:
    """Return the active `NPForwardContext`, or `None` if unset.

    Checks `ForwardContext.additional_kwargs` first, then falls back to the
    standalone context set by `set_np_forward_context` (used by tests and
    external platform plugins that do not enter vLLM's `set_forward_context`).
    """
    if is_forward_context_available():
        ctx = get_forward_context().additional_kwargs.get(NP_FORWARD_CONTEXT_KEY)
        if ctx is not None:
            return ctx
    return _np_forward_context


class NPContextBinding:
    """Handle returned by `NPManager.bind_forward_context`.

    Inside vLLM's `set_forward_context(...)`, the binding is applied
    immediately to `ForwardContext.additional_kwargs` so it stays scoped to the
    active forward pass even without a nested `with` block. Outside
    `set_forward_context`, use it as a `with` context manager to scope the
    fallback context cleanly.
    """

    def __init__(self, ctx: NPForwardContext) -> None:
        self.ctx = ctx
        self._fc_kwargs: dict | None = None
        self._prev_fc_val: object = _SENTINEL
        self._prev_fallback: NPForwardContext | None = None
        self._entered_fallback: bool = False

        if is_forward_context_available():
            kwargs = get_forward_context().additional_kwargs
            self._fc_kwargs = kwargs
            self._prev_fc_val = kwargs.get(NP_FORWARD_CONTEXT_KEY, _SENTINEL)
            kwargs[NP_FORWARD_CONTEXT_KEY] = ctx

    def __enter__(self) -> NPForwardContext:
        global _np_forward_context
        if self._fc_kwargs is None:
            self._prev_fallback = _np_forward_context
            _np_forward_context = self.ctx
            self._entered_fallback = True
        return self.ctx

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        global _np_forward_context
        if self._fc_kwargs is not None:
            if self._prev_fc_val is _SENTINEL:
                self._fc_kwargs.pop(NP_FORWARD_CONTEXT_KEY, None)
            else:
                self._fc_kwargs[NP_FORWARD_CONTEXT_KEY] = self._prev_fc_val
        if self._entered_fallback:
            _np_forward_context = self._prev_fallback
            self._entered_fallback = False


@contextmanager
def set_np_forward_context(
    req_id: str | int | None = None,
    *,
    is_dummy_run: bool = False,
) -> Iterator[NPForwardContext]:
    """Scope an `NPForwardContext` for a single forward pass."""
    hashed_id = None if (is_dummy_run or req_id is None) else hash_req_id(req_id)
    ctx = NPForwardContext(req_id=hashed_id, is_dummy_run=is_dummy_run)
    with NPContextBinding(ctx):
        yield ctx
