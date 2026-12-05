# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and integration tests for Host NetworkParallelStage & NPManager."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn
from transformers import LlamaConfig

from np_core.protocol import (
    OpCode,
    PacketHeader,
    deserialize_tensors,
    hash_req_id,
)
from np_core.transport import NPTransport, TransportError
from vllm.config import (
    CompilationConfig,
    NetworkParallelConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.compilation import CompilationMode
from vllm.distributed.network_parallel import (
    NP_FORWARD_CONTEXT_KEY,
    NetworkParallelStage,
    NPManager,
    ensure_np_shutdown,
    get_np_forward_context,
    get_np_manager,
    maybe_build_np_manager,
    maybe_build_np_stage,
    set_np_forward_context,
)
from vllm.distributed.network_parallel.metal_adapter import forward_mlx
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.llama import LlamaModel
from vllm.model_executor.models.qwen3 import Qwen3Model
from vllm.model_executor.models.transformers.base import Base as TransformersBase
from vllm.model_executor.models.utils import AutoWeightsLoader, PPMissingLayer
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.cpu.standalone_model_runner import StandaloneCPUModelRunner
from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def _free_loopback_addr() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        host, port = s.getsockname()
    return f"{host}:{port}"


ForwardCallback = Callable[
    [PacketHeader, torch.Tensor, torch.Tensor | None],
    tuple[torch.Tensor, torch.Tensor | None],
]


class MockTCPWorker:
    """In-process loopback TCP mock worker speaking the NP01 wire protocol."""

    def __init__(
        self,
        host_return_addr: str,
        forward_fn: ForwardCallback | None = None,
    ) -> None:
        self._forward_fn = forward_fn or (
            lambda _hdr, h, r: (h * 2.0 + 1.0, r + 0.5 if r is not None else None)
        )
        self.transport = NPTransport(
            next_device=host_return_addr,
            listen_addr="127.0.0.1:0",
            timeout=5.0,
        )
        assert self.transport.bound_address_str is not None
        self.listen_addr: str = self.transport.bound_address_str

        self.forward_headers: list[PacketHeader] = []
        self.cleared_req_ids: list[int] = []
        self.ping_count: int = 0
        self.errors: list[Exception] = []

        self._clear_event = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                header, payload = self.transport.recv_packet()
            except TransportError:
                if self._stop.is_set():
                    return
                continue
            except Exception as exc:  # pragma: no cover
                self.errors.append(exc)
                return

            try:
                if header.op_code == OpCode.PING:
                    self.ping_count += 1
                    self.transport.reply_ping(header.req_id)
                elif header.op_code == OpCode.CLEAR_KV:
                    self.cleared_req_ids.append(header.req_id)
                    self._clear_event.set()
                elif header.op_code == OpCode.FORWARD:
                    self.forward_headers.append(header)
                    h, r = deserialize_tensors(header, payload, ndim=2)
                    out_h, out_r = self._forward_fn(header, h, r)
                    self.transport.send_tensor(
                        header.req_id, header.seq_pos, out_h, out_r
                    )
            except Exception as exc:  # pragma: no cover
                self.errors.append(exc)
                return

    def wait_for_clears(self, count: int, timeout: float = 5.0) -> list[int]:
        end = time.monotonic() + timeout
        while len(self.cleared_req_ids) < count and time.monotonic() < end:
            self._clear_event.wait(timeout=0.05)
            self._clear_event.clear()
        return list(self.cleared_req_ids)

    def close(self) -> None:
        self._stop.set()
        self.transport.close()
        self._thread.join(timeout=2.0)


class _FakeTPGroup:
    """In-process TP group mock for testing rank-0 TCP I/O + broadcast."""

    def __init__(self, world_size: int, rank: int, shared: dict[str, Any]):
        self.world_size = world_size
        self.rank_in_group = rank
        self._shared = shared
        self.broadcast_calls = 0

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        key = f"tensor_{self.broadcast_calls}"
        self.broadcast_calls += 1
        if self.rank_in_group == src:
            self._shared[key] = tensor.clone()
            return tensor
        tensor.copy_(self._shared[key])
        return tensor

    def broadcast_object(self, obj: Any | None = None, src: int = 0) -> Any:
        key = f"obj_{self.broadcast_calls}"
        if self.rank_in_group == src:
            self._shared[key] = obj
            return obj
        return self._shared[key]


class _FakePPGroup:
    def __init__(self, is_last_rank: bool, world_size: int = 2, rank: int = 0):
        self.is_last_rank = is_last_rank
        self.is_first_rank = rank == 0
        self.world_size = world_size
        self.rank_in_group = rank


class _TinyDecoderLayer(nn.Module):
    """Minimal deterministic decoder layer matching vLLM's (h, r) contract."""

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        hidden_size = vllm_config.model_config.hf_config.hidden_size
        eps = vllm_config.model_config.hf_config.rms_norm_eps
        self.input_layernorm = RMSNorm(hidden_size, eps=eps)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=eps)
        self.mlp = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        # Incorporate positions so seq_pos mismatches would change logits.
        pos_scale = 1.0 + 0.01 * positions.to(dtype=hidden_states.dtype).unsqueeze(-1)
        hidden_states = self.proj(hidden_states) * pos_scale
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(nn.functional.silu(hidden_states))
        return hidden_states, residual


@pytest.fixture(autouse=True)
def _cleanup_np_manager():
    yield
    ensure_np_shutdown()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("seq_pos", "seq_len"),
    [
        (0, 5),  # initial prefill
        (5, 3),  # chunked prefill
        (8, 1),  # single-token decode
    ],
)
def test_stage_forward_roundtrip_dtypes_and_positions(
    dtype: torch.dtype, seq_pos: int, seq_len: int
) -> None:
    host_addr = _free_loopback_addr()
    worker = MockTCPWorker(host_addr)
    stage = NetworkParallelStage(
        next_device=worker.listen_addr,
        host_device=host_addr,
    )
    try:
        # Must not register trainable parameters or buffers.
        assert list(stage.parameters()) == []
        assert list(stage.buffers()) == []
        assert stage.state_dict() == {}

        hidden = torch.randn(seq_len, 16, dtype=dtype)
        residual = torch.randn(seq_len, 16, dtype=dtype)
        positions = torch.arange(seq_pos, seq_pos + seq_len, dtype=torch.long)

        with set_np_forward_context("req-roundtrip"):
            out_h, out_r = stage(hidden, residual, positions)

        assert out_h.device == hidden.device
        assert out_h.dtype == dtype
        assert out_r is not None
        assert out_r.device == residual.device
        assert out_r.dtype == dtype
        torch.testing.assert_close(out_h, hidden * 2.0 + 1.0, atol=0, rtol=0)
        torch.testing.assert_close(out_r, residual + 0.5, atol=0, rtol=0)

        assert len(worker.forward_headers) == 1
        hdr = worker.forward_headers[0]
        assert hdr.req_id == hash_req_id("req-roundtrip")
        assert hdr.seq_pos == seq_pos
        assert hdr.seq_len == seq_len
        assert hdr.hidden_dim == 16
        assert hdr.has_residual is True
        assert worker.errors == []
    finally:
        stage.close()
        worker.close()


def test_stage_raises_when_remote_drops_residual() -> None:
    host_addr = _free_loopback_addr()
    worker = MockTCPWorker(host_addr, forward_fn=lambda _hdr, h, _r: (h, None))
    stage = NetworkParallelStage(
        next_device=worker.listen_addr,
        host_device=host_addr,
    )
    try:
        h = torch.randn(2, 8, dtype=torch.float32)
        r = torch.randn(2, 8, dtype=torch.float32)
        pos = torch.tensor([0, 1], dtype=torch.long)
        with (
            set_np_forward_context("req-drop-r"),
            pytest.raises(RuntimeError, match="dropped residual"),
        ):
            stage(h, r, pos)
    finally:
        stage.close()
        worker.close()


def test_stage_dummy_and_unset_context_bypass_tcp() -> None:
    host_addr = _free_loopback_addr()
    worker = MockTCPWorker(host_addr)
    stage = NetworkParallelStage(
        next_device=worker.listen_addr,
        host_device=host_addr,
    )
    try:
        h = torch.randn(4, 16, dtype=torch.float32)
        r = torch.randn(4, 16, dtype=torch.float32)
        pos = torch.arange(4, dtype=torch.long)

        # 1. No NP context set at all -> bypass.
        out_h, out_r = stage(h, r, pos)
        assert out_h is h and out_r is r

        # 2. Explicit dummy/profiling context -> bypass.
        with set_np_forward_context("req-dummy", is_dummy_run=True):
            out_h, out_r = stage(h, r, pos)
        assert out_h is h and out_r is r

        # 3. Via NPManager.bind_forward_context(..., is_dummy_run=True) -> bypass.
        np_cfg = NetworkParallelConfig(
            np_enable=True,
            np_local_layers="0:2",
            next_device=worker.listen_addr,
            host_device=host_addr,
        )
        manager = NPManager(np_cfg, transport=stage.transport)
        with manager.bind_forward_context(["_dummy_req_0"], is_dummy_run=True):
            out_h, out_r = stage(h, r, pos)
        assert out_h is h and out_r is r

        assert worker.forward_headers == []
        assert worker.errors == []
    finally:
        stage.close()
        worker.close()


def test_stage_tp_rank_coordination() -> None:
    host_addr = _free_loopback_addr()
    worker = MockTCPWorker(host_addr)
    shared: dict[str, Any] = {}
    tp0 = _FakeTPGroup(world_size=2, rank=0, shared=shared)
    tp1 = _FakeTPGroup(world_size=2, rank=1, shared=shared)

    stage0 = NetworkParallelStage(
        next_device=worker.listen_addr,
        host_device=host_addr,
        tp_group=tp0,
    )
    stage1 = NetworkParallelStage(
        next_device=worker.listen_addr,
        host_device=host_addr,
        tp_group=tp1,
    )
    try:
        assert stage0.transport is not None
        assert stage1.transport is None

        h = torch.randn(3, 16, dtype=torch.float32)
        r = torch.randn(3, 16, dtype=torch.float32)
        pos = torch.tensor([2, 3, 4], dtype=torch.long)

        with set_np_forward_context("req-tp"):
            out_h0, out_r0 = stage0(h, r, pos)
            out_h1, out_r1 = stage1(h, r, pos)

        # Remote worker must receive exactly ONE packet across all TP ranks.
        assert len(worker.forward_headers) == 1
        assert worker.forward_headers[0].seq_pos == 2

        torch.testing.assert_close(out_h0, h * 2.0 + 1.0, atol=0, rtol=0)
        torch.testing.assert_close(out_r0, r + 0.5, atol=0, rtol=0)
        torch.testing.assert_close(out_h1, out_h0, atol=0, rtol=0)
        torch.testing.assert_close(out_r1, out_r0, atol=0, rtol=0)
        assert tp0.broadcast_calls == 2
        assert tp1.broadcast_calls == 2
    finally:
        stage0.close()
        stage1.close()
        worker.close()


def test_stage_tp_coordination_when_worker_adds_residual() -> None:
    """HF Transformers path sends residual=None; np_worker returns (out_h, out_r)."""
    host_addr = _free_loopback_addr()
    worker = MockTCPWorker(
        host_addr,
        forward_fn=lambda _hdr, h, _r: (h + 3.0, h * 0.25),
    )
    shared: dict[str, Any] = {}
    tp0 = _FakeTPGroup(world_size=2, rank=0, shared=shared)
    tp1 = _FakeTPGroup(world_size=2, rank=1, shared=shared)
    stage0 = NetworkParallelStage(
        next_device=worker.listen_addr, host_device=host_addr, tp_group=tp0
    )
    stage1 = NetworkParallelStage(
        next_device=worker.listen_addr, host_device=host_addr, tp_group=tp1
    )
    try:
        h = torch.randn(1, 3, 8, dtype=torch.float32)
        pos = torch.tensor([[0, 1, 2]], dtype=torch.long)
        with set_np_forward_context("req-hf-tp"):
            out_h0, out_r0 = stage0(h, None, pos)
            out_h1, out_r1 = stage1(h, None, pos)

        assert len(worker.forward_headers) == 1
        assert out_h0.shape == (1, 3, 8)
        assert out_r0 is not None and out_r0.shape == (1, 3, 8)
        torch.testing.assert_close(out_h1, out_h0, atol=0, rtol=0)
        torch.testing.assert_close(out_r1, out_r0, atol=0, rtol=0)
    finally:
        stage0.close()
        stage1.close()
        worker.close()


def test_stage_and_manager_pp_non_last_rank_are_noops() -> None:
    pp_non_last = _FakePPGroup(is_last_rank=False, world_size=2, rank=0)
    unreachable = _free_loopback_addr()
    host_addr = _free_loopback_addr()

    stage = NetworkParallelStage(
        next_device=unreachable,
        host_device=host_addr,
        pp_group=pp_non_last,
    )
    assert stage.transport is None

    h = torch.randn(2, 8)
    r = torch.randn(2, 8)
    pos = torch.tensor([0, 1])
    with set_np_forward_context("req-pp0"):
        out_h, out_r = stage(h, r, pos)
    assert out_h is h and out_r is r

    np_cfg = NetworkParallelConfig(
        np_enable=True,
        np_local_layers="0:2",
        next_device=unreachable,
        host_device=host_addr,
    )
    manager = NPManager(np_cfg, pp_group=pp_non_last)
    assert manager.transport is None
    assert manager.is_io_rank is False
    manager.on_requests_finished(["req-pp0"])
    manager.shutdown()


def test_startup_health_check_ping() -> None:
    host_addr = _free_loopback_addr()
    worker = MockTCPWorker(host_addr)
    np_cfg = NetworkParallelConfig(
        np_enable=True,
        np_local_layers="0:2",
        next_device=worker.listen_addr,
        host_device=host_addr,
    )
    manager = NPManager(np_cfg, check_health=True)
    try:
        assert worker.ping_count == 1
        rtt = manager.check_health()
        assert rtt is not None and rtt >= 0.0
        assert worker.ping_count == 2
    finally:
        manager.shutdown()
        worker.close()

    dead_addr = _free_loopback_addr()
    bad_cfg = NetworkParallelConfig(
        np_enable=True,
        np_local_layers="0:2",
        next_device=dead_addr,
        host_device=_free_loopback_addr(),
    )
    with pytest.raises(RuntimeError, match="startup health check failed"):
        NPManager(bad_cfg, check_health=True)


def test_mlx_host_exchanges_bfloat16_and_clears_request():
    mx = pytest.importorskip("mlx.core")
    from np_core.mlx import to_mlx, to_torch

    host_addr = _free_loopback_addr()
    worker = MockTCPWorker(
        host_addr, lambda _header, hidden, residual: (hidden, residual)
    )
    try:
        config = VllmConfig(
            parallel_config=ParallelConfig(
                network_parallel_config=NetworkParallelConfig(
                    np_enable=True,
                    np_local_layers="0:2",
                    next_device=worker.listen_addr,
                    host_device=host_addr,
                )
            )
        )
        manager = maybe_build_np_manager(config)
        stage = maybe_build_np_stage(config)
        assert manager is not None and stage is not None

        bits = torch.tensor([[[1, -1], [127, -127]]], dtype=torch.int16)
        hidden, residual = (to_mlx(t.view(torch.bfloat16)) for t in (bits, -bits))
        with manager.bind_forward_context([], is_dummy_run=True):
            out_h, out_r = forward_mlx(stage, hidden, residual, 0)
        assert out_h is hidden and out_r is residual

        with manager.bind_forward_context(["metal-request"]):
            out_h, out_r = forward_mlx(stage, hidden, residual, 3)
        assert out_r is not None
        assert out_h.dtype == out_r.dtype == mx.bfloat16
        assert torch.equal(to_torch(out_h).view(torch.int16), bits)
        assert torch.equal(to_torch(out_r).view(torch.int16), -bits)

        (header,) = worker.forward_headers
        assert (header.seq_pos, header.seq_len) == (3, 2)
        manager.on_requests_finished(["metal-request"])
        assert worker.wait_for_clears(1) == [header.req_id]
        assert worker.errors == []
    finally:
        worker.close()


def test_manager_single_request_invariant_and_forward_context() -> None:
    host_addr = _free_loopback_addr()
    worker = MockTCPWorker(host_addr)
    np_cfg = NetworkParallelConfig(
        np_enable=True,
        np_local_layers="0:2",
        next_device=worker.listen_addr,
        host_device=host_addr,
    )
    manager = NPManager(np_cfg)
    try:
        # Rejects batch size > 1 on real runs.
        with pytest.raises(RuntimeError, match="at most 1 concurrent request"):
            manager.bind_forward_context(["req-a", "req-b"], is_dummy_run=False)

        # Allows > 1 dummy reqs without error.
        with manager.bind_forward_context(["_dummy_0", "_dummy_1"], is_dummy_run=True):
            ctx = get_np_forward_context()
            assert ctx is not None and ctx.is_dummy_run and ctx.req_id is None

        # Standalone context manager (e.g., external platform plugin).
        with manager.bind_forward_context(["req-metal"], is_dummy_run=False):
            ctx = get_np_forward_context()
            assert ctx is not None
            assert ctx.is_dummy_run is False
            assert ctx.req_id == hash_req_id("req-metal")
        assert get_np_forward_context() is None

        # Inside vLLM set_forward_context: populates ForwardContext.additional_kwargs.
        vllm_cfg = VllmConfig(
            parallel_config=ParallelConfig(network_parallel_config=np_cfg),
        )
        with set_forward_context(None, vllm_cfg):
            manager.bind_forward_context(["req-fc"], is_dummy_run=False)
            fc = get_forward_context()
            ctx = fc.additional_kwargs[NP_FORWARD_CONTEXT_KEY]
            assert ctx.req_id == hash_req_id("req-fc")
            assert ctx.is_dummy_run is False
        assert get_np_forward_context() is None
    finally:
        manager.shutdown()
        worker.close()


def test_manager_clear_kv_cache_and_runner_finish_requests() -> None:
    host_addr = _free_loopback_addr()
    worker = MockTCPWorker(host_addr)
    np_cfg = NetworkParallelConfig(
        np_enable=True,
        np_local_layers="0:2",
        next_device=worker.listen_addr,
        host_device=host_addr,
    )
    manager = NPManager(np_cfg)
    try:
        # Exercise GPUModelRunner.finish_requests directly with finished,
        # aborted (both in finished_req_ids), and preempted requests.
        removed: list[str] = []
        runner_stub = SimpleNamespace(
            pooling_runner=None,
            speculator=None,
            np_manager=manager,
            _remove_request=removed.append,
        )
        sched_out = SchedulerOutput.make_empty()
        sched_out.finished_req_ids = {"req-finished", "req-aborted"}
        sched_out.preempted_req_ids = {"req-preempted", "req-aborted"}

        GPUModelRunner.finish_requests(runner_stub, sched_out)

        cleared = worker.wait_for_clears(3)
        expected = {
            hash_req_id("req-finished"),
            hash_req_id("req-aborted"),
            hash_req_id("req-preempted"),
        }
        assert set(cleared) == expected
        # Duplicate req-aborted across finished + preempted sent only once.
        assert len(cleared) == 3
        assert set(removed) == {"req-finished", "req-aborted", "req-preempted"}

        # Exercise StandaloneCPUModelRunner.finish_requests as well.
        cpu_removed: list[str] = []
        cpu_stub = SimpleNamespace(
            pooling_runner=None,
            np_manager=manager,
            _remove_request=cpu_removed.append,
        )
        cpu_sched_out = SchedulerOutput.make_empty()
        cpu_sched_out.finished_req_ids = {"req-cpu-done"}
        StandaloneCPUModelRunner.finish_requests(cpu_stub, cpu_sched_out)
        cleared_after_cpu = worker.wait_for_clears(4)
        assert hash_req_id("req-cpu-done") in cleared_after_cpu
        assert cpu_removed == ["req-cpu-done"]

        # Non-zero TP rank does not emit duplicate Clear KV Cache packets.
        tp1 = _FakeTPGroup(world_size=2, rank=1, shared={})
        non_owner = NPManager(np_cfg, tp_group=tp1)
        assert non_owner.transport is None
        non_owner.on_requests_finished(["req-ignored"])
        non_owner.shutdown()
        assert len(worker.cleared_req_ids) == 4

        assert worker.errors == []
    finally:
        manager.shutdown()
        assert get_np_manager() is None
        worker.close()


def test_tiny_llama_model_split_loopback_exact_logits(dist_init) -> None:
    """Split a 4-layer LlamaModel 0:2 (Host) + 2:4 (mock TCP worker) and
    verify logits match the unsplit reference model bit-for-bit."""
    torch.manual_seed(42)
    hf_cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        rms_norm_eps=1e-5,
    )

    def _make_cfg(np_cfg: NetworkParallelConfig) -> VllmConfig:
        cfg = VllmConfig(
            parallel_config=ParallelConfig(network_parallel_config=np_cfg),
            compilation_config=CompilationConfig(mode=CompilationMode.NONE),
        )
        # Lightweight ModelConfig stub with our tiny LlamaConfig (no HF download).
        cfg.model_config = SimpleNamespace(
            hf_config=hf_cfg,
            hf_text_config=hf_cfg,
            get_total_num_hidden_layers=lambda: hf_cfg.num_hidden_layers,
        )
        return cfg

    # 1. Build unsplit 4-layer reference LlamaModel + LM Head.
    ref_cfg = _make_cfg(NetworkParallelConfig(np_enable=False))
    with set_current_vllm_config(ref_cfg):
        ref_model = LlamaModel(
            vllm_config=ref_cfg,
            prefix="model",
            layer_type=_TinyDecoderLayer,
        )
    assert ref_model.np_stage is None
    assert (ref_model.start_layer, ref_model.end_layer) == (0, 4)
    nn.init.normal_(ref_model.embed_tokens.weight, std=0.02)
    lm_head = nn.Linear(hf_cfg.hidden_size, hf_cfg.vocab_size, bias=False)

    # 2. Spin up mock TCP loopback worker holding layers 2 and 3.
    host_addr = _free_loopback_addr()
    remote_layers = nn.ModuleList([ref_model.layers[2], ref_model.layers[3]])

    def _remote_forward(
        header: PacketHeader,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        pos = torch.arange(
            header.seq_pos,
            header.seq_pos + header.seq_len,
            dtype=torch.long,
        )
        with torch.no_grad():
            for layer in remote_layers:
                hidden_states, residual = layer(pos, hidden_states, residual)
        return hidden_states, residual

    worker = MockTCPWorker(host_addr, forward_fn=_remote_forward)

    # 3. Build split Host LlamaModel (0:2) backed by NPManager + NetworkParallelStage.
    np_cfg = NetworkParallelConfig(
        np_enable=True,
        np_local_layers="0:2",
        next_device=worker.listen_addr,
        host_device=host_addr,
    )
    split_cfg = _make_cfg(np_cfg)
    manager = maybe_build_np_manager(split_cfg)
    assert manager is not None

    try:
        with set_current_vllm_config(split_cfg):
            split_model = LlamaModel(
                vllm_config=split_cfg,
                prefix="model",
                layer_type=_TinyDecoderLayer,
            )

        assert (split_model.start_layer, split_model.end_layer) == (0, 2)
        assert isinstance(split_model.layers[2], PPMissingLayer)
        assert isinstance(split_model.layers[3], PPMissingLayer)
        assert isinstance(split_model.np_stage, NetworkParallelStage)
        # Reuses NPManager's single persistent transport.
        assert split_model.np_stage.transport is manager.transport
        assert list(split_model.np_stage.parameters()) == []

        # Load full checkpoint weights into split model via AutoWeightsLoader;
        # remote layers 2..3 must be skipped cleanly without errors.
        full_weights = list(ref_model.named_parameters())
        loaded = AutoWeightsLoader(split_model).load_weights(full_weights)
        assert any(name.startswith("layers.0.") for name in loaded)
        assert any(name.startswith("layers.1.") for name in loaded)
        assert not any(name.startswith("layers.2.") for name in loaded)
        assert not any(name.startswith("layers.3.") for name in loaded)
        assert "norm.weight" in loaded
        assert "embed_tokens.weight" in loaded

        # 4. Run prefill (seq_pos=0, seq_len=4) and decode (seq_pos=4, seq_len=1).
        for step_ids, step_pos in [
            (torch.tensor([1, 5, 12, 3]), torch.tensor([0, 1, 2, 3])),
            (torch.tensor([9]), torch.tensor([4])),
        ]:
            with torch.no_grad():
                ref_hidden = ref_model(step_ids, step_pos, None)
                ref_logits = lm_head(ref_hidden)

                with (
                    set_forward_context(None, split_cfg),
                    manager.bind_forward_context(["req-llama"], is_dummy_run=False),
                ):
                    split_hidden = split_model(step_ids, step_pos, None)
                split_logits = lm_head(split_hidden)

            torch.testing.assert_close(split_logits, ref_logits, atol=0, rtol=0)

        assert [h.seq_pos for h in worker.forward_headers] == [0, 4]
        assert [h.seq_len for h in worker.forward_headers] == [4, 1]

        # 5. Finish request -> Clear KV Cache sent over the same connection.
        manager.on_requests_finished(["req-llama"])
        assert worker.wait_for_clears(1) == [hash_req_id("req-llama")]
        assert worker.errors == []
    finally:
        manager.shutdown()
        worker.close()


def test_tiny_qwen3_model_split_loopback_exact_logits(
    dist_init, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Qwen3Model invokes NetworkParallelStage between local layers
    and final RMSNorm, matching an unsplit reference bit-for-bit."""
    torch.manual_seed(7)
    hf_cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        rms_norm_eps=1e-5,
    )

    class _TinyQwen3Layer(nn.Module):
        def __init__(self, config, cache_config, quant_config, prefix="") -> None:
            super().__init__()
            self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            self.post_attention_layernorm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.mlp = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        def forward(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if residual is None:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
            else:
                hidden_states, residual = self.input_layernorm(hidden_states, residual)
            hidden_states = self.proj(hidden_states)
            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual
            )
            return self.mlp(nn.functional.silu(hidden_states)), residual

    monkeypatch.setattr(Qwen3Model, "decoder_layer_type", _TinyQwen3Layer)

    def _make_cfg(np_cfg: NetworkParallelConfig) -> VllmConfig:
        cfg = VllmConfig(
            parallel_config=ParallelConfig(network_parallel_config=np_cfg),
            compilation_config=CompilationConfig(mode=CompilationMode.NONE),
        )
        cfg.model_config = SimpleNamespace(
            hf_config=hf_cfg,
            hf_text_config=hf_cfg,
            get_total_num_hidden_layers=lambda: hf_cfg.num_hidden_layers,
        )
        return cfg

    ref_cfg = _make_cfg(NetworkParallelConfig(np_enable=False))
    with set_current_vllm_config(ref_cfg):
        ref_model = Qwen3Model(vllm_config=ref_cfg, prefix="model")
    assert ref_model.np_stage is None
    nn.init.normal_(ref_model.embed_tokens.weight, std=0.02)

    host_addr = _free_loopback_addr()
    remote_layers = nn.ModuleList([ref_model.layers[2], ref_model.layers[3]])

    def _remote_forward(header, hidden_states, residual):
        pos = torch.arange(header.seq_pos, header.seq_pos + header.seq_len)
        with torch.no_grad():
            for layer in remote_layers:
                hidden_states, residual = layer(pos, hidden_states, residual)
        return hidden_states, residual

    worker = MockTCPWorker(host_addr, forward_fn=_remote_forward)
    np_cfg = NetworkParallelConfig(
        np_enable=True,
        np_local_layers="0:2",
        next_device=worker.listen_addr,
        host_device=host_addr,
    )
    split_cfg = _make_cfg(np_cfg)
    manager = maybe_build_np_manager(split_cfg)
    assert manager is not None

    try:
        with set_current_vllm_config(split_cfg):
            split_model = Qwen3Model(vllm_config=split_cfg, prefix="model")
        assert isinstance(split_model.np_stage, NetworkParallelStage)
        AutoWeightsLoader(split_model).load_weights(list(ref_model.named_parameters()))

        ids = torch.tensor([2, 7, 11])
        pos = torch.tensor([0, 1, 2])
        with torch.no_grad():
            ref_out = ref_model(ids, pos, None)
            with (
                set_forward_context(None, split_cfg),
                manager.bind_forward_context(["req-qwen3"], is_dummy_run=False),
            ):
                split_out = split_model(ids, pos, None)
        torch.testing.assert_close(split_out, ref_out, atol=0, rtol=0)
    finally:
        manager.shutdown()
        worker.close()


def test_transformers_base_run_np_stage_folds_residual() -> None:
    """Verify TransformersForCausalLM's _run_np_stage folds returned residual."""
    host_addr = _free_loopback_addr()
    worker = MockTCPWorker(
        host_addr,
        forward_fn=lambda _hdr, h, _r: (h * 2.0, h * 3.0),
    )
    stage = NetworkParallelStage(
        next_device=worker.listen_addr,
        host_device=host_addr,
    )
    try:
        stub = SimpleNamespace(
            np_stage=stage,
            _np_positions=torch.tensor([[0, 1, 2]], dtype=torch.long),
        )
        h = torch.ones(1, 3, 8, dtype=torch.float32)
        with set_np_forward_context("req-hf"):
            # Tensor output case.
            out = TransformersBase._run_np_stage(stub, None, (), h)
            torch.testing.assert_close(out, torch.full_like(h, 5.0))
            # Tuple output case.
            out_t = TransformersBase._run_np_stage(stub, None, (), (h, "extra"))
            assert isinstance(out_t, tuple) and out_t[1] == "extra"
            torch.testing.assert_close(out_t[0], torch.full_like(h, 5.0))
    finally:
        stage.close()
        worker.close()


def test_maybe_build_np_stage_skips_draft_depth_and_disabled() -> None:
    disabled_cfg = VllmConfig(
        parallel_config=ParallelConfig(
            network_parallel_config=NetworkParallelConfig(np_enable=False)
        ),
    )
    assert maybe_build_np_manager(disabled_cfg) is None
    assert maybe_build_np_stage(disabled_cfg, num_hidden_layers=4) is None

    np_cfg = NetworkParallelConfig(
        np_enable=True,
        np_local_layers="0:2",
        next_device=_free_loopback_addr(),
        host_device=_free_loopback_addr(),
    )
    enabled_cfg = VllmConfig(
        parallel_config=ParallelConfig(network_parallel_config=np_cfg),
    )
    enabled_cfg.model_config = SimpleNamespace(get_total_num_hidden_layers=lambda: 8)
    # Auxiliary / draft model with different layer count does not get NP stage.
    assert maybe_build_np_stage(enabled_cfg, num_hidden_layers=2) is None
