"""fastsft: Generalized, Triton-kernel-accelerated SFT framework for custom LLMs."""

from fastsft.config import (
    PROFILES,
    TradeoffConfig,
    get_profile,
    recommend_profile,
)
from fastsft.memory import MemoryEstimate, estimate_memory
from fastsft.models import (
    ModelSpec,
    PatchReport,
    patch_model,
)
from fastsft.data import CompletionOnlyCollator, SequencePacker, build_packed_causal_mask
from fastsft.distributed import (
    DistributedConfig,
    cleanup_distributed,
    init_distributed,
    is_main_process,
    make_distributed_sampler,
    wrap_model_distributed,
)
from fastsft.trainer import SFTTrainer, TrainConfig, TrainResult

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "PROFILES",
    "TradeoffConfig",
    "get_profile",
    "recommend_profile",
    "MemoryEstimate",
    "estimate_memory",
    "ModelSpec",
    "PatchReport",
    "patch_model",
    "CompletionOnlyCollator",
    "SequencePacker",
    "build_packed_causal_mask",
    "DistributedConfig",
    "init_distributed",
    "cleanup_distributed",
    "is_main_process",
    "make_distributed_sampler",
    "wrap_model_distributed",
    "SFTTrainer",
    "TrainConfig",
    "TrainResult",
]
