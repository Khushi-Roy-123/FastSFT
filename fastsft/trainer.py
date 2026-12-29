"""Generalized, kernel-accelerated SFT trainer for any custom PyTorch LLM."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn

from fastsft.config import TradeoffConfig
from fastsft.distributed import DistributedConfig, is_main_process, no_sync_context, wrap_model_distributed
from fastsft.kernels.cross_entropy import fast_cross_entropy, fast_linear_cross_entropy
from fastsft.models import ModelSpec, PatchReport, get_lm_head_weight, patch_model


@dataclass
class TrainConfig:
    """Standard training loop hyperparameters (independent of kernel tradeoffs)."""

    max_steps: int = 100
    grad_accum_steps: int = 1
    learning_rate: float = 2e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 10
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    log_every: int = 10
    output_dir: str | None = None
    save_adapter_only: bool = True
    seed: int = 42


@dataclass
class TrainResult:
    """Summary returned by :meth:`SFTTrainer.train`."""

    steps: int
    total_tokens: int
    elapsed_sec: float
    tokens_per_sec: float
    peak_vram_gb: float
    final_loss: float
    losses: list[float] = field(default_factory=list)
    patch_report: PatchReport | None = None

    def summary(self) -> str:
        return (
            f"steps={self.steps} | tokens={self.total_tokens:,} | "
            f"speed={self.tokens_per_sec:,.0f} tok/s | peak_vram={self.peak_vram_gb:.2f} GB | "
            f"final_loss={self.final_loss:.4f} | elapsed={self.elapsed_sec:.1f}s"
        )


def _amp_dtype(precision: str) -> torch.dtype | None:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return None


def _build_optimizer(model: nn.Module, trade: TradeoffConfig, cfg: TrainConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No trainable parameters found in model.")

    if trade.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.learning_rate, momentum=0.9, weight_decay=cfg.weight_decay)

    if trade.optimizer == "adamw_8bit":
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        except ImportError as exc:
            raise ImportError("optimizer='adamw_8bit' requires bitsandbytes.") from exc

    use_fused = torch.cuda.is_available() and all(p.is_cuda for p in params)
    return torch.optim.AdamW(
        params,
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        fused=use_fused,
    )


def _lr_at_step(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.learning_rate * float(step + 1) / float(max(1, cfg.warmup_steps))
    if cfg.max_steps <= cfg.warmup_steps:
        return cfg.learning_rate
    progress = min(1.0, float(step - cfg.warmup_steps) / float(cfg.max_steps - cfg.warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.learning_rate * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)


class SFTTrainer:
    """Model-agnostic SFT trainer integrating ``fastsft`` kernels and tradeoffs.

    Loss computation automatically selects the lowest-VRAM path supported by the
    model:
      1. If ``tradeoff.ce_mode == "linear_chunked"`` and the model provides
         ``spec.hidden_forward`` (or a ``forward_hidden`` method) plus an
         accessible ``lm_head`` weight, uses :func:`fast_linear_cross_entropy`
         so the full ``(B*T, V)`` logits tensor is **never materialized**.
      2. Otherwise, calls ``model(input_ids, attention_mask=...)`` and passes
         the returned logits into :func:`fast_cross_entropy`.
    """

    def __init__(
        self,
        model: nn.Module,
        tradeoff: TradeoffConfig,
        train_cfg: TrainConfig,
        spec: ModelSpec | None = None,
        patch: bool = True,
        optimizer: torch.optim.Optimizer | None = None,
        distributed: DistributedConfig | None = None,
    ) -> None:
        self.tradeoff = tradeoff
        self.train_cfg = train_cfg
        self.spec = spec or ModelSpec()
        self.dist_cfg = distributed or DistributedConfig()
        self.patch_report: PatchReport | None = None

        if patch:
            model, self.patch_report = patch_model(model, tradeoff, spec=self.spec)
        if self.dist_cfg.strategy != "none":
            model = wrap_model_distributed(model, self.dist_cfg, spec=self.spec)
        self.model = model
        self.optimizer = optimizer or _build_optimizer(model, tradeoff, train_cfg)
        self.amp_dtype = _amp_dtype(tradeoff.mixed_precision)
        self.use_scaler = tradeoff.mixed_precision == "fp16" and next(model.parameters()).is_cuda
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler)

        # Unwrap DDP/FSDP handle cleanly when checking custom hidden_forward / lm_head
        self._raw_model = model.module if hasattr(model, "module") else model
        self._hidden_fn = self.spec.hidden_forward or getattr(self._raw_model, "forward_hidden", None)
        self._lm_head_w = get_lm_head_weight(self._raw_model, self.spec)

    def _compute_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        attn_mask = batch.get("attention_mask")
        doc_ids = batch.get("doc_ids")
        pos_ids = batch.get("position_ids")

        # Causal shift: predict token t+1 from position t
        shift_labels = labels[:, 1:]

        if (
            self.tradeoff.ce_mode == "linear_chunked"
            and self._hidden_fn is not None
            and self._lm_head_w is not None
        ):
            if self.spec.hidden_forward is not None:
                hidden = self.spec.hidden_forward(self.model, input_ids, attn_mask)
            elif doc_ids is not None:
                hidden = self._hidden_fn(input_ids, attn_mask, doc_ids=doc_ids, position_ids=pos_ids)
            else:
                hidden = self._hidden_fn(input_ids, attn_mask)
            shift_hidden = hidden[:, :-1, :]
            return fast_linear_cross_entropy(
                shift_hidden,
                self._lm_head_w,
                shift_labels,
                ignore_index=self.spec.ignore_index,
                chunk_size=self.tradeoff.ce_chunk_size,
                softcap=self.spec.logit_softcap,
                label_smoothing=self.tradeoff.label_smoothing,
                recompute_logits=self.tradeoff.ce_recompute_logits,
                use_triton=self.tradeoff.use_triton,
            )

        kwargs = {}
        if attn_mask is not None:
            kwargs["attention_mask"] = attn_mask
        if doc_ids is not None:
            kwargs["doc_ids"] = doc_ids
            kwargs["position_ids"] = pos_ids
        out = self.model(input_ids, **kwargs)
        logits = out.logits if hasattr(out, "logits") else out
        shift_logits = logits[:, :-1, :]
        use_ce_triton = self.tradeoff.use_triton and self.tradeoff.ce_mode != "eager"
        return fast_cross_entropy(
            shift_logits,
            shift_labels,
            ignore_index=self.spec.ignore_index,
            softcap=self.spec.logit_softcap,
            label_smoothing=self.tradeoff.label_smoothing,
            inplace=self.tradeoff.ce_inplace,
            use_triton=use_ce_triton,
        )

    def _to_device(self, batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
        return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    def train(self, dataloader: Iterable[dict[str, torch.Tensor]]) -> TrainResult:
        torch.manual_seed(self.train_cfg.seed)
        device = next(self.model.parameters()).device
        is_cuda = device.type == "cuda"
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)

        log_path: Path | None = None
        if self.train_cfg.output_dir and is_main_process():
            out_dir = Path(self.train_cfg.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "tradeoff_config.json").write_text(json.dumps(self.tradeoff.to_dict(), indent=2))
            (out_dir / "train_config.json").write_text(json.dumps(asdict(self.train_cfg), indent=2))
            log_path = out_dir / "metrics.jsonl"

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        data_iter = iter(dataloader)

        def _next_batch() -> dict[str, torch.Tensor]:
            nonlocal data_iter
            try:
                return next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                return next(data_iter)

        losses: list[float] = []
        total_tokens = 0
        t0 = time.perf_counter()

        for step in range(self.train_cfg.max_steps):
            lr = _lr_at_step(step, self.train_cfg)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            step_loss = 0.0
            for micro_idx in range(self.train_cfg.grad_accum_steps):
                is_last = micro_idx == self.train_cfg.grad_accum_steps - 1
                batch = self._to_device(_next_batch(), device)
                total_tokens += int(batch["input_ids"].numel())
                with no_sync_context(self.model, should_sync=is_last):
                    with torch.amp.autocast(
                        device_type=device.type,
                        dtype=self.amp_dtype,
                        enabled=(is_cuda and self.amp_dtype is not None),
                    ):
                        loss = self._compute_loss(batch) / self.train_cfg.grad_accum_steps
                    self.scaler.scale(loss).backward()
                step_loss += float(loss.detach().item())

            if self.train_cfg.max_grad_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    self.train_cfg.max_grad_norm,
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            losses.append(step_loss)

            if log_path is not None and is_main_process():
                rec = {"step": step + 1, "loss": round(step_loss, 5), "lr": lr}
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

            if is_main_process() and ((step + 1) % self.train_cfg.log_every == 0 or step == 0):
                elapsed = time.perf_counter() - t0
                tps = total_tokens / max(elapsed, 1e-6)
                vram = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if is_cuda else 0.0
                print(
                    f"[step {step + 1:4d}/{self.train_cfg.max_steps}] "
                    f"loss={step_loss:.4f} | lr={lr:.2e} | {tps:,.0f} tok/s | peak_vram={vram:.2f} GB"
                )

        if is_cuda:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        peak_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if is_cuda else 0.0

        if self.train_cfg.output_dir and is_main_process():
            self.save_checkpoint(Path(self.train_cfg.output_dir) / "checkpoint_final.pt")

        return TrainResult(
            steps=self.train_cfg.max_steps,
            total_tokens=total_tokens,
            elapsed_sec=round(elapsed, 3),
            tokens_per_sec=round(total_tokens / max(elapsed, 1e-6), 1),
            peak_vram_gb=round(peak_gb, 3),
            final_loss=round(losses[-1], 5) if losses else float("nan"),
            losses=losses,
            patch_report=self.patch_report,
        )

    def save_checkpoint(self, path: str | Path) -> Path:
        """Save trainable parameters (LoRA adapters or full weights) to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = self.model.module if hasattr(self.model, "module") else self.model
        if self.train_cfg.save_adapter_only and self.tradeoff.lora_r > 0:
            state = {k: v.cpu() for k, v in raw.state_dict().items() if "lora_A" in k or "lora_B" in k}
        else:
            state = {k: v.cpu() for k, v in raw.state_dict().items()}
        torch.save({"state_dict": state, "tradeoff": self.tradeoff.to_dict()}, target)
        return target
