# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest
import torch

from vllm.config import (
    ModelConfig,
    NetworkParallelConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.utils import get_pp_indices
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    make_layers,
)


def _np_vllm_config(np_local_layers: str | None) -> VllmConfig:
    """An 80-layer model served with NP holding `np_local_layers`."""
    return VllmConfig(
        model_config=ModelConfig(
            "facebook/opt-125m", hf_overrides={"num_hidden_layers": 80}
        ),
        parallel_config=ParallelConfig(
            network_parallel_config=NetworkParallelConfig(
                np_enable=np_local_layers is not None,
                np_local_layers=np_local_layers,
                next_device="127.0.0.1:29500",
                host_device="127.0.0.1:29501",
            )
        ),
    )


@pytest.mark.parametrize(
    ("np_local_layers", "pp_size", "partition", "goldens"),
    [
        (None, 1, None, [(0, 80)]),
        (None, 2, None, [(0, 40), (40, 80)]),
        ("0:40", 1, None, [(0, 40)]),
        ("0:40", 2, None, [(0, 20), (20, 40)]),
        # VLLM_PP_LAYER_PARTITION splits the host's local layers only.
        ("0:40", 2, "10,30", [(0, 10), (10, 40)]),
    ],
)
def test_network_parallel_partition(
    monkeypatch: pytest.MonkeyPatch, np_local_layers, pp_size, partition, goldens
):
    if partition is not None:
        monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)
    with set_current_vllm_config(_np_vllm_config(np_local_layers)):
        assert [get_pp_indices(80, r, pp_size) for r in range(pp_size)] == goldens
        # Stacks of another depth (draft or auxiliary models) are not sliced.
        assert get_pp_indices(6, 0, 1) == (0, 6)


def test_network_parallel_partition_rejects_full_model_split(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "40,40")
    with (
        set_current_vllm_config(_np_vllm_config("0:40")),
        pytest.raises(ValueError, match="num_hidden_layers=40"),
    ):
        get_pp_indices(80, 0, 2)


def test_network_parallel_make_layers_skips_remote_weights(dist_init):
    """Remote layers are `PPMissingLayer`s: no parameters, weights skipped."""
    with set_current_vllm_config(_np_vllm_config("0:40")):
        start, end, layers = make_layers(
            80, lambda prefix: torch.nn.Linear(2, 2, bias=False), "layers"
        )
    assert (start, end) == (0, 40)
    assert [isinstance(layer, PPMissingLayer) for layer in layers] == [False] * 40 + [
        True
    ] * 40
    assert sum(p.numel() for p in layers.parameters()) == 40 * 4

    model = torch.nn.Module()
    model.layers = layers
    weights = [(f"layers.{i}.weight", torch.full((2, 2), float(i))) for i in range(80)]
    loaded = AutoWeightsLoader(model).load_weights(weights)
    assert loaded == {f"layers.{i}.weight" for i in range(40)}
    assert torch.equal(layers[39].weight, torch.full((2, 2), 39.0))


def test_custom_layer_partition(monkeypatch: pytest.MonkeyPatch):
    with monkeypatch.context() as m:

        def _verify(partition_str, num_layers, pp_size, goldens):
            bak = os.environ.get("VLLM_PP_LAYER_PARTITION", None)
            m.setenv("VLLM_PP_LAYER_PARTITION", partition_str)
            for pp_rank, golden in enumerate(goldens):
                assert get_pp_indices(num_layers, pp_rank, pp_size) == golden
            if bak is not None:
                m.setenv("VLLM_PP_LAYER_PARTITION", bak)

        # Even partition
        _verify("5,5,5,5", 20, 4, [(0, 5), (5, 10), (10, 15), (15, 20)])
        # Balanced partition
        _verify("4,6,6,4", 20, 4, [(0, 4), (4, 10), (10, 16), (16, 20)])
        # Put reminder somewhere
        _verify("5,6,5,6", 22, 4, [(0, 5), (5, 11), (11, 16), (16, 22)])
        # A single stage, such as a draft model under PP, holds every layer
        _verify("5,5,5,5", 6, 1, [(0, 6)])
        # Invalid partition strings
        with pytest.raises(ValueError):
            _verify("5,5,5,5,", 20, 4, [(0, 5), (5, 10), (10, 15), (15, 20)])
        with pytest.raises(ValueError):
            _verify("5,5,5,a", 20, 4, [(0, 5), (5, 10), (10, 15), (15, 20)])
        # Wrong number of partitions
        with pytest.raises(ValueError):
            _verify("5,5,5", 20, 4, [(0, 5), (5, 10), (10, 15), (15, 20)])
        # Wrong number of layers
        with pytest.raises(ValueError):
            _verify("5,5,5,5", 21, 4, [(0, 5), (5, 10), (10, 15), (15, 20)])
        # Negative layer count
        with pytest.raises(ValueError):
            _verify("-1,5", 4, 2, [(0, -1), (-1, 4)])


@pytest.mark.parametrize(
    "num_hidden_layers,pp_size,pp_rank,indices",
    [
        # pp_size 2
        (2, 2, 0, (0, 1)),
        (2, 2, 1, (1, 2)),
        (3, 2, 0, (0, 2)),
        (3, 2, 1, (2, 3)),
        # pp_size 3
        (3, 3, 0, (0, 1)),
        (3, 3, 1, (1, 2)),
        (3, 3, 2, (2, 3)),
        (4, 3, 0, (0, 1)),
        (4, 3, 1, (1, 3)),
        (4, 3, 2, (3, 4)),
        (5, 3, 0, (0, 2)),
        (5, 3, 1, (2, 4)),
        (5, 3, 2, (4, 5)),
    ],
)
def test_uneven_auto_partition(
    num_hidden_layers: int,
    pp_size: int,
    pp_rank: int,
    indices: tuple[int, int],
):
    assert indices == get_pp_indices(num_hidden_layers, pp_rank, pp_size)
