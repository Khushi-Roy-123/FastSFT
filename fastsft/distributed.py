"""Multi-GPU DDP and FSDP distributed training helpers for FastSFT.

Designed to stay completely optional and zero-friction:
    - Single-GPU / non-distributed launches work identically with ``strategy="none"``.
    - ``strategy="ddp"`` wraps any ``nn.Module`` in ``DistributedDataParallel``
      with ``gradient_as_bucket_view=True`` to save gradient buffer memory.
    - ``strategy="fsdp"`` wraps decoder blocks (auto-discovered via
      ``ModelSpec.layers_attr``) using PyTorch FSDP with ``MixedPrecision`` and
      optional ``CPUOffload``.
"""

from __future__ import annotations

import functools
import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler

from fastsft.models import ModelSpec, _find_layers_list

DistStrategy = Literal["none", "ddp", "fsdp"]
ShardingMode = Literal["full_shard", "shard_grad_op", "no_shard"]


@dataclass(frozen=True)
class DistributedConfig:
    """Configuration for single-node or multi-node DDP / FSDP training."""

    strategy: DistStrategy = "none"
    backend: str | None = None  # defaults to "nccl" on CUDA, "gloo" on CPU
    sharding_strategy: ShardingMode = "full_shard"
    mixed_precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    find_unused_parameters: bool = False
    gradient_as_bucket_view: bool = True
    cpu_offload: bool = False

    def validate(self) -> None:
        if self.strategy not in ("none", "ddp", "fsdp"):
            raise ValueError(f"Invalid distributed strategy: {self.strategy!r}")
        if self.sharding_strategy not in ("full_shard", "shard_grad_op", "no_shard"):
            raise ValueError(f"Invalid sharding_strategy: {self.sharding_strategy!r}")
        if self.mixed_precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"Invalid mixed_precision: {self.mixed_precision!r}")


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def init_distributed(backend: str | None = None) -> tuple[int, int, int]:
    """Initialize ``torch.distributed`` from ``torchrun`` environment variables.

    Returns ``(rank, local_rank, world_size)``. Safe to call in non-distributed
    scripts where ``WORLD_SIZE`` is absent or ``1``.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return 0, 0, 1

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    chosen_backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")

    if chosen_backend == "nccl" and torch.cuda.is_available() and local_rank < torch.cuda.device_count():
        torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend=chosen_backend, init_method="env://")
    return rank, local_rank, world_size


def cleanup_distributed() -> None:
    if is_distributed():
        dist.destroy_process_group()


def make_distributed_sampler(
    dataset: Dataset,
    shuffle: bool = True,
    seed: int = 42,
    drop_last: bool = False,
) -> DistributedSampler | None:
    """Return a ``DistributedSampler`` when running multi-process, else ``None``."""
    if get_world_size() <= 1:
        return None
    return DistributedSampler(
        dataset,
        num_replicas=get_world_size(),
        rank=get_rank(),
        shuffle=shuffle,
        seed=seed,
        drop_last=drop_last,
    )


def no_sync_context(model: nn.Module, should_sync: bool):
    """Suppress DDP/FSDP gradient all-reduce on intermediate grad-accum steps."""
    if not should_sync and hasattr(model, "no_sync"):
        return model.no_sync()
    return nullcontext()


def _resolve_fsdp_sharding(mode: ShardingMode):
    from torch.distributed.fsdp import ShardingStrategy

    mapping = {
        "full_shard": ShardingStrategy.FULL_SHARD,
        "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
        "no_shard": ShardingStrategy.NO_SHARD,
    }
    return mapping[mode]


def _resolve_fsdp_mixed_precision(mode: str):
    from torch.distributed.fsdp import MixedPrecision

    if mode == "bf16":
        return MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16)
    if mode == "fp16":
        return MixedPrecision(param_dtype=torch.float16, reduce_dtype=torch.float16, buffer_dtype=torch.float16)
    return None


def wrap_model_distributed(
    model: nn.Module,
    dist_cfg: DistributedConfig,
    spec: ModelSpec | None = None,
) -> nn.Module:
    """Wrap any ``nn.Module`` with DDP or FSDP according to ``dist_cfg``."""
    dist_cfg.validate()
    if dist_cfg.strategy == "none":
        return model

    if not is_distributed():
        init_distributed(dist_cfg.backend)
    if not is_distributed():
        return model

    if dist_cfg.strategy == "ddp":
        device_ids = None
        if torch.cuda.is_available() and next(model.parameters()).is_cuda:
            device_ids = [torch.cuda.current_device()]
        return DDP(
            model,
            device_ids=device_ids,
            find_unused_parameters=dist_cfg.find_unused_parameters,
            gradient_as_bucket_view=dist_cfg.gradient_as_bucket_view,
        )

    # FSDP path
    from torch.distributed.fsdp import CPUOffload, FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    layers = _find_layers_list(model, spec or ModelSpec())
    auto_wrap_policy = None
    if layers is not None and len(layers) > 0:
        layer_cls = {type(layers[0])}
        auto_wrap_policy = functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=layer_cls,
        )

    cpu_offload = CPUOffload(offload_params=True) if dist_cfg.cpu_offload else None
    mp_policy = _resolve_fsdp_mixed_precision(dist_cfg.mixed_precision)
    sharding = _resolve_fsdp_sharding(dist_cfg.sharding_strategy)

    device_id: Any = torch.cuda.current_device() if torch.cuda.is_available() else None
    return FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=sharding,
        mixed_precision=mp_policy,
        cpu_offload=cpu_offload,
        device_id=device_id,
        use_orig_params=True,
    )
