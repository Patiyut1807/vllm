# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING, Self

from pydantic import model_validator

from vllm.config.utils import CompileFactors, config, get_compile_factors
from vllm.logger import init_logger
from vllm.utils.network_utils import split_host_port

if TYPE_CHECKING:
    from vllm.config.vllm import VllmConfig

logger = init_logger(__name__)


@config
class NetworkParallelConfig:
    """Configuration for network parallelism (NP).

    With NP, this host runs only its local slice of the transformer layers and
    streams activations through remote workers for the remaining layers."""

    np_enable: bool = False
    """Enable network parallelism. Requires `--np-local-layers`,
    `--next-device` and `--host-device`."""

    np_local_layers: str | None = None
    """Half-open range `start:end` of the transformer layers held by this host,
    e.g. `0:40`. `start` must be 0 and `end` less than the model's number of
    layers."""

    next_device: str | None = None
    """`host:port` of the first remote worker, e.g. `192.168.1.50:29500`."""

    host_device: str | None = None
    """`host:port` on which this host receives the activations returned by the
    last remote worker, e.g. `192.168.1.10:29501`."""

    @property
    def local_layers(self) -> tuple[int, int]:
        """`np_local_layers` parsed as `(start, end)`."""
        try:
            start, end = map(int, (self.np_local_layers or "").split(":"))
        except ValueError:
            raise ValueError(
                f"np_local_layers must be 'start:end', got {self.np_local_layers!r}."
            ) from None
        return start, end

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if not self.np_enable:
            return self
        start, end = self.local_layers
        if start != 0 or end <= start:
            raise ValueError(
                "np_local_layers must be '0:end' with end > 0 "
                f"(this host holds the first layers), got {self.np_local_layers!r}."
            )
        for name in ("next_device", "host_device"):
            value = getattr(self, name)
            try:
                host, port = split_host_port(value or "")
            except (ValueError, IndexError):
                host, port = "", 0
            if not host or not 0 < port < 65536:
                raise ValueError(f"{name} must be 'host:port', got {value!r}.")
        return self

    def verify_with_vllm_config(self, vllm_config: "VllmConfig") -> None:
        """Check the layer range against the model and force the execution
        mode NP supports: eager (socket I/O cannot be captured in a CUDA graph
        or compiled graph) and one sequence per batch."""
        if not self.np_enable:
            return
        if (model_config := vllm_config.model_config) is not None:
            num_layers = model_config.get_total_num_hidden_layers()
            if self.local_layers[1] >= num_layers:
                raise ValueError(
                    f"np_local_layers {self.np_local_layers!r} must leave at least "
                    f"one of the model's {num_layers} layers to remote workers."
                )
            if not model_config.enforce_eager:
                logger.warning(
                    "Network parallelism does not support CUDA graphs or "
                    "torch.compile; enforcing eager mode."
                )
                model_config.enforce_eager = True
        if vllm_config.scheduler_config.max_num_seqs != 1:
            logger.warning(
                "Network parallelism supports one sequence per batch only; "
                "setting max_num_seqs=1."
            )
            vllm_config.scheduler_config.max_num_seqs = 1
        if vllm_config.cache_config.enable_prefix_caching:
            logger.warning(
                "Disabling prefix caching for network parallelism because remote "
                "workers cannot reuse KV cache across requests."
            )
            vllm_config.cache_config.enable_prefix_caching = False

    def compile_factors(self) -> CompileFactors:
        return get_compile_factors(self, {"next_device", "host_device"})


def get_np_local_layers(num_hidden_layers: int) -> tuple[int, int] | None:
    """This host's NP layer range, if NP is enabled and `num_hidden_layers` is
    the layer count of the model being served."""
    from vllm.config.vllm import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None or vllm_config.model_config is None:
        return None
    np_config = vllm_config.parallel_config.network_parallel_config
    # ponytail: the backbone is told apart from draft/auxiliary stacks by its
    # layer count; a draft as deep as the target would be sliced too.
    if (
        not np_config.np_enable
        or num_hidden_layers != vllm_config.model_config.get_total_num_hidden_layers()
    ):
        return None
    return np_config.local_layers
