"""Low-level Triton kernels with automatic PyTorch fallbacks."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU/no-triton fallback
    triton = None
    tl = None
    HAS_TRITON = False


def can_use_triton(tensor: torch.Tensor, enabled: bool = True) -> bool:
    """Return True when Triton kernels are available and safe for ``tensor``."""
    return bool(enabled and HAS_TRITON and tensor.is_cuda)


from fastsft.kernels.rmsnorm import fast_add_rmsnorm, fast_rmsnorm  # noqa: E402
from fastsft.kernels.layernorm import fast_layernorm  # noqa: E402
from fastsft.kernels.swiglu import fast_swiglu  # noqa: E402
from fastsft.kernels.geglu import fast_geglu  # noqa: E402
from fastsft.kernels.rope import fast_rope  # noqa: E402
from fastsft.kernels.flash_varlen import (  # noqa: E402
    doc_ids_to_cu_seqlens,
    fast_flash_varlen_attn,
)
from fastsft.kernels.cross_entropy import (  # noqa: E402
    fast_cross_entropy,
    fast_linear_cross_entropy,
)
from fastsft.kernels.lora import FusedLoRALinear  # noqa: E402

__all__ = [
    "HAS_TRITON",
    "can_use_triton",
    "fast_rmsnorm",
    "fast_add_rmsnorm",
    "fast_layernorm",
    "fast_swiglu",
    "fast_geglu",
    "fast_rope",
    "fast_flash_varlen_attn",
    "doc_ids_to_cu_seqlens",
    "fast_cross_entropy",
    "fast_linear_cross_entropy",
    "FusedLoRALinear",
]
