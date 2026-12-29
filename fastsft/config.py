"""User-controlled speed vs VRAM tradeoff configuration and presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Literal

SwiGLUMode = Literal["eager", "fused_cache", "fused_recompute"]
CEMode = Literal["eager", "fused", "linear_chunked"]
CheckpointMode = Literal["none", "smart", "full"]
QuantMode = Literal["none", "nf4", "int8"]
OptimizerMode = Literal["adamw_fused", "adamw_8bit", "sgd"]
PrecisionMode = Literal["bf16", "fp16", "fp32"]


@dataclass(frozen=True)
class TradeoffConfig:
    """Explicit control surface for choosing compute speed vs GPU VRAM.

    Every kernel and memory-saving lever can be toggled individually, or loaded
    from one of the named presets in ``PROFILES`` and customized with
    :meth:`with_overrides`.
    """

    name: str = "balanced"

    # Low-level Triton kernels
    use_triton: bool = True
    rmsnorm_kernel: bool = True
    layernorm_kernel: bool = True
    swiglu_mode: SwiGLUMode = "fused_recompute"
    geglu_mode: SwiGLUMode = "fused_recompute"
    rope_kernel: bool = True
    rope_inplace: bool = True
    ce_mode: CEMode = "linear_chunked"
    ce_chunk_size: int = 1024
    ce_inplace: bool = True
    ce_recompute_logits: bool = True
    label_smoothing: float = 0.0
    fused_lora: bool = True

    # Activation memory & compute
    gradient_checkpointing: CheckpointMode = "smart"
    checkpoint_every_n: int = 2
    use_torch_compile: bool = False

    # Weight & optimizer memory
    quantization: QuantMode = "none"
    optimizer: OptimizerMode = "adamw_fused"
    mixed_precision: PrecisionMode = "bf16"

    # Adapter parameters (set lora_r=0 for full fine-tuning)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0

    # Data packing
    pack_sequences: bool = True

    def validate(self) -> None:
        if self.swiglu_mode not in ("eager", "fused_cache", "fused_recompute"):
            raise ValueError(f"Invalid swiglu_mode: {self.swiglu_mode!r}")
        if self.geglu_mode not in ("eager", "fused_cache", "fused_recompute"):
            raise ValueError(f"Invalid geglu_mode: {self.geglu_mode!r}")
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {self.label_smoothing}")
        if self.ce_mode not in ("eager", "fused", "linear_chunked"):
            raise ValueError(f"Invalid ce_mode: {self.ce_mode!r}")
        if self.ce_chunk_size <= 0:
            raise ValueError(f"ce_chunk_size must be > 0, got {self.ce_chunk_size}")
        if self.gradient_checkpointing not in ("none", "smart", "full"):
            raise ValueError(f"Invalid gradient_checkpointing: {self.gradient_checkpointing!r}")
        if self.checkpoint_every_n < 1:
            raise ValueError(f"checkpoint_every_n must be >= 1, got {self.checkpoint_every_n}")
        if self.quantization not in ("none", "nf4", "int8"):
            raise ValueError(f"Invalid quantization: {self.quantization!r}")
        if self.optimizer not in ("adamw_fused", "adamw_8bit", "sgd"):
            raise ValueError(f"Invalid optimizer: {self.optimizer!r}")
        if self.mixed_precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"Invalid mixed_precision: {self.mixed_precision!r}")
        if self.lora_r < 0:
            raise ValueError(f"lora_r must be >= 0, got {self.lora_r}")
        if self.lora_r > 0 and self.lora_alpha <= 0:
            raise ValueError(f"lora_alpha must be > 0 when lora_r > 0, got {self.lora_alpha}")

    def with_overrides(self, **kwargs) -> "TradeoffConfig":
        """Return a validated copy with selected fields overridden."""
        cfg = replace(self, **kwargs)
        cfg.validate()
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)


PROFILES: dict[str, TradeoffConfig] = {
    "max_speed": TradeoffConfig(
        name="max_speed",
        rmsnorm_kernel=True,
        swiglu_mode="fused_cache",
        rope_kernel=True,
        rope_inplace=False,
        ce_mode="fused",
        ce_chunk_size=2048,
        ce_inplace=True,
        ce_recompute_logits=False,
        fused_lora=True,
        gradient_checkpointing="none",
        quantization="none",
        optimizer="adamw_fused",
        mixed_precision="bf16",
        lora_r=16,
        lora_alpha=32,
        pack_sequences=True,
    ),
    "balanced": TradeoffConfig(
        name="balanced",
        rmsnorm_kernel=True,
        swiglu_mode="fused_recompute",
        rope_kernel=True,
        rope_inplace=True,
        ce_mode="linear_chunked",
        ce_chunk_size=1024,
        ce_recompute_logits=True,
        fused_lora=True,
        gradient_checkpointing="smart",
        checkpoint_every_n=2,
        quantization="none",
        optimizer="adamw_fused",
        mixed_precision="bf16",
        lora_r=16,
        lora_alpha=32,
        pack_sequences=True,
    ),
    "low_vram": TradeoffConfig(
        name="low_vram",
        rmsnorm_kernel=True,
        swiglu_mode="fused_recompute",
        rope_kernel=True,
        rope_inplace=True,
        ce_mode="linear_chunked",
        ce_chunk_size=512,
        ce_recompute_logits=True,
        fused_lora=True,
        gradient_checkpointing="full",
        quantization="nf4",
        optimizer="adamw_8bit",
        mixed_precision="bf16",
        lora_r=16,
        lora_alpha=32,
        pack_sequences=True,
    ),
    "extreme_vram": TradeoffConfig(
        name="extreme_vram",
        rmsnorm_kernel=True,
        swiglu_mode="fused_recompute",
        rope_kernel=True,
        rope_inplace=True,
        ce_mode="linear_chunked",
        ce_chunk_size=256,
        ce_recompute_logits=True,
        fused_lora=True,
        gradient_checkpointing="full",
        quantization="nf4",
        optimizer="sgd",
        mixed_precision="bf16",
        lora_r=8,
        lora_alpha=16,
        pack_sequences=False,
    ),
}


def get_profile(name: str, **overrides) -> TradeoffConfig:
    """Return a named preset profile with optional overrides."""
    if name not in PROFILES:
        valid = ", ".join(sorted(PROFILES))
        raise KeyError(f"Unknown profile {name!r}. Valid profiles: {valid}")
    cfg = PROFILES[name]
    if overrides:
        cfg = cfg.with_overrides(**overrides)
    return cfg


def recommend_profile(
    total_params: int,
    hidden_size: int,
    num_layers: int,
    vocab_size: int,
    seq_len: int,
    batch_size: int,
    vram_budget_gb: float,
    lora_r: int = 16,
) -> TradeoffConfig:
    """Pick the fastest preset profile whose estimated peak VRAM fits within budget."""
    from fastsft.memory import estimate_memory

    order = ("max_speed", "balanced", "low_vram", "extreme_vram")
    for name in order:
        cfg = get_profile(name, lora_r=lora_r, lora_alpha=max(1, 2 * lora_r))
        est = estimate_memory(
            total_params=total_params,
            hidden_size=hidden_size,
            num_layers=num_layers,
            vocab_size=vocab_size,
            seq_len=seq_len,
            batch_size=batch_size,
            config=cfg,
        )
        if est.peak_total_gb <= vram_budget_gb * 0.9:
            return cfg
    return get_profile("extreme_vram", lora_r=min(8, lora_r), lora_alpha=max(1, 2 * min(8, lora_r)))
