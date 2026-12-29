"""Analytical peak VRAM estimator to guide speed vs VRAM tradeoff selection."""

from __future__ import annotations

from dataclasses import dataclass

from fastsft.config import TradeoffConfig

_GB = 1024 ** 3


@dataclass(frozen=True)
class MemoryEstimate:
    """Estimated GPU memory breakdown in gigabytes (GiB)."""

    weights_gb: float
    gradients_gb: float
    optimizer_gb: float
    activations_gb: float
    logits_gb: float
    eager_logits_gb: float
    peak_total_gb: float
    logits_saved_gb: float

    def summary(self) -> str:
        return (
            f"weights={self.weights_gb:.2f} GB | grads={self.gradients_gb:.2f} GB | "
            f"optim={self.optimizer_gb:.2f} GB | acts={self.activations_gb:.2f} GB | "
            f"logits={self.logits_gb:.2f} GB (saved {self.logits_saved_gb:.2f} GB vs eager) | "
            f"est_peak={self.peak_total_gb:.2f} GB"
        )


def _bytes_per_param(precision: str, quantization: str) -> float:
    if quantization == "nf4":
        return 0.56  # 4-bit NF4 + double-quant metadata overhead
    if quantization == "int8":
        return 1.05  # 8-bit weights + scaling factors
    if precision in ("bf16", "fp16"):
        return 2.0
    return 4.0


def _optim_bytes_per_trainable_param(optimizer: str, precision: str) -> float:
    if optimizer == "sgd":
        return 4.0  # momentum buffer (fp32) or minimal state
    if optimizer == "adamw_8bit":
        return 2.0  # 8-bit m and v states
    # Fused AdamW keeps fp32 master moments (8 bytes/param) + possible fp32 copy
    return 8.0 if precision != "fp32" else 8.0


def estimate_memory(
    total_params: int,
    hidden_size: int,
    num_layers: int,
    vocab_size: int,
    seq_len: int,
    batch_size: int,
    config: TradeoffConfig,
    intermediate_size: int | None = None,
    trainable_params: int | None = None,
) -> MemoryEstimate:
    """Estimate peak training VRAM for a decoder-only Transformer under ``config``."""
    config.validate()
    inter = intermediate_size or int(hidden_size * 8 / 3)
    if trainable_params is None:
        if config.lora_r > 0:
            # Typical 7 linear projections per layer (q,k,v,o,gate,up,down)
            per_layer = (
                4 * (hidden_size * config.lora_r + config.lora_r * hidden_size)
                + 3 * (hidden_size + inter) * config.lora_r
            )
            trainable_params = per_layer * num_layers
        else:
            trainable_params = total_params

    w_bytes = total_params * _bytes_per_param(config.mixed_precision, config.quantization)
    if config.lora_r > 0:
        # LoRA adapter weights stored in fp32/bf16
        w_bytes += trainable_params * 2.0

    grad_bytes = trainable_params * (2.0 if config.mixed_precision in ("bf16", "fp16") else 4.0)
    opt_bytes = trainable_params * _optim_bytes_per_trainable_param(config.optimizer, config.mixed_precision)

    # Activation memory per layer per token (rough standard Transformer accounting)
    act_elem = 2.0 if config.mixed_precision in ("bf16", "fp16") else 4.0
    per_layer_tokens = batch_size * seq_len
    if config.swiglu_mode == "fused_recompute":
        mlp_factor = 2.0 * inter  # gate + up kept; silu(gate)*up recomputed
    elif config.swiglu_mode == "fused_cache":
        mlp_factor = 3.0 * inter
    else:
        mlp_factor = 4.0 * inter  # eager saves silu intermediate + grad buffers

    rmsnorm_factor = 2.0 * hidden_size if not config.rmsnorm_kernel else 0.0
    base_per_layer = per_layer_tokens * (4.0 * hidden_size + mlp_factor + rmsnorm_factor) * act_elem

    if config.gradient_checkpointing == "full":
        # Store layer input boundary only + peak single-layer backward workspace
        boundary = per_layer_tokens * hidden_size * act_elem * num_layers
        act_bytes = boundary + base_per_layer
    elif config.gradient_checkpointing == "smart":
        frac = 1.0 / max(1, config.checkpoint_every_n)
        kept = int(round(num_layers * frac))
        boundary = per_layer_tokens * hidden_size * act_elem * (num_layers - kept)
        act_bytes = boundary + base_per_layer * max(1, kept)
    else:
        act_bytes = base_per_layer * num_layers

    # Cross-entropy logits memory (the #1 hidden VRAM hog for large vocabularies)
    tokens_total = batch_size * seq_len
    eager_logits_bytes = tokens_total * vocab_size * 4.0 * 2.0  # logits fp32 + grad/softmax buffer
    if config.ce_mode == "linear_chunked":
        chunk_tokens = min(tokens_total, config.ce_chunk_size)
        logits_bytes = chunk_tokens * vocab_size * 4.0  # single chunk buffer in fp32
    elif config.ce_mode == "fused":
        # Logits materialized in bf16/fp16 (if mixed) or fp32, grad fused in-place
        logits_bytes = tokens_total * vocab_size * act_elem
    else:
        logits_bytes = eager_logits_bytes

    total_bytes = w_bytes + grad_bytes + opt_bytes + act_bytes + logits_bytes
    return MemoryEstimate(
        weights_gb=round(w_bytes / _GB, 3),
        gradients_gb=round(grad_bytes / _GB, 3),
        optimizer_gb=round(opt_bytes / _GB, 3),
        activations_gb=round(act_bytes / _GB, 3),
        logits_gb=round(logits_bytes / _GB, 3),
        eager_logits_gb=round(eager_logits_bytes / _GB, 3),
        peak_total_gb=round(total_bytes / _GB, 3),
        logits_saved_gb=round(max(0.0, eager_logits_bytes - logits_bytes) / _GB, 3),
    )
