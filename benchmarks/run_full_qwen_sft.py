#!/usr/bin/env python3
"""Full SFT training runner for FastSFT on a local HF model + parquet dataset.

Matches the archived Unsloth pilot_8gb_1k_v2 protocol apples-to-apples:
  max_steps=1000, bs=1, grad_accum=16 (eff_batch=16), max_seq_len=1536,
  drop_overlength=True, trailing EOS, completion-only loss, LoRA r=16/alpha=32,
  lr=1.5e-4, cosine schedule, warmup_steps=50, weight_decay=0.01, seed=42,
  eval_every=250 on val_500.parquet, save_every=250.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fastsft import (
    CompletionOnlyCollator,
    ModelSpec,
    get_profile,
    patch_model,
)
from fastsft.kernels.cross_entropy import fast_cross_entropy, fast_linear_cross_entropy
from fastsft.models import get_lm_head_weight

UNSLOTH_PILOT_REF = {
    "run": "pilot_8gb_1k_v2",
    "steps": 1000,
    "eff_batch": 16,
    "weights": "nf4_4bit",
    "checkpointing": "unsloth",
    "wall_sec": 5569.3,
    "sec_per_step": 5.569,
    "peak_alloc_gb": 4.205,
    "peak_reserved_gb": 4.597,
    "train_loss": 0.4930,
    "eval_loss_step_500": 0.4571,
}


def _load_examples(
    parquet_path: Path,
    tokenizer,
    max_seq_len: int,
    max_examples: int | None = None,
    shuffle: bool = False,
    seed: int = 42,
) -> tuple[list[dict[str, list[int]]], int]:
    """Load prompt/response pairs, append EOS if needed, drop overlength."""
    table = pq.read_table(parquet_path, columns=["prompt", "response"])
    prompts = table["prompt"].to_pylist()
    responses = table["response"].to_pylist()

    indices = list(range(len(prompts)))
    if shuffle:
        random.Random(seed).shuffle(indices)

    eos_id = tokenizer.eos_token_id
    items: list[dict[str, list[int]]] = []
    dropped = 0

    for idx in indices:
        p_ids = tokenizer(prompts[idx], add_special_tokens=False)["input_ids"]
        r_ids = tokenizer(responses[idx], add_special_tokens=False)["input_ids"]
        if not r_ids or r_ids[-1] != eos_id:
            r_ids = r_ids + [eos_id]
        if len(p_ids) + len(r_ids) > max_seq_len:
            dropped += 1
            continue
        items.append({
            "input_ids": p_ids + r_ids,
            "labels": [-100] * len(p_ids) + r_ids,
        })
        if max_examples is not None and len(items) >= max_examples:
            break

    return items, dropped


def _cosine_lr(step: int, max_steps: int, warmup_steps: int, lr: float, min_lr_ratio: float) -> float:
    if step < warmup_steps:
        return lr * float(step + 1) / float(max(1, warmup_steps))
    if max_steps <= warmup_steps:
        return lr
    progress = min(1.0, float(step - warmup_steps) / float(max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _compute_loss(
    model,
    batch: dict[str, torch.Tensor],
    trade,
    spec: ModelSpec,
    lm_head_w: torch.Tensor | None,
) -> tuple[torch.Tensor, int]:
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    attn_mask = batch.get("attention_mask")
    shift_labels = labels[:, 1:]
    valid_tokens = int((shift_labels != spec.ignore_index).sum().item())

    if trade.ce_mode == "linear_chunked" and spec.hidden_forward is not None and lm_head_w is not None:
        hidden = spec.hidden_forward(model, input_ids, attn_mask)
        loss = fast_linear_cross_entropy(
            hidden[:, :-1, :],
            lm_head_w,
            shift_labels,
            ignore_index=spec.ignore_index,
            chunk_size=trade.ce_chunk_size,
            softcap=spec.logit_softcap,
            label_smoothing=trade.label_smoothing,
            recompute_logits=trade.ce_recompute_logits,
            use_triton=trade.use_triton,
        )
        return loss, valid_tokens

    out = model(input_ids, attention_mask=attn_mask)
    logits = out.logits if hasattr(out, "logits") else out
    use_triton = trade.use_triton and trade.ce_mode != "eager"
    loss = fast_cross_entropy(
        logits[:, :-1, :],
        shift_labels,
        ignore_index=spec.ignore_index,
        softcap=spec.logit_softcap,
        label_smoothing=trade.label_smoothing,
        inplace=trade.ce_inplace,
        use_triton=use_triton,
    )
    return loss, valid_tokens


@torch.no_grad()
def _evaluate(
    model,
    val_batches: list[dict[str, torch.Tensor]],
    trade,
    spec: ModelSpec,
    lm_head_w: torch.Tensor | None,
    device: torch.device,
) -> tuple[float, float]:
    """Return token-weighted eval loss and wall time in seconds."""
    was_training = model.training
    model.eval()
    t0 = time.perf_counter()
    total_loss_sum = 0.0
    total_valid = 0

    for raw in val_batches:
        batch = {k: v.to(device, non_blocking=True) for k, v in raw.items()}
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, n_valid = _compute_loss(model, batch, trade, spec, lm_head_w)
        if n_valid > 0:
            total_loss_sum += float(loss.item()) * n_valid
            total_valid += n_valid

    torch.cuda.synchronize(device)
    if was_training:
        model.train()
    return total_loss_sum / max(1, total_valid), time.perf_counter() - t0


def _adapter_state(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_A" in k or "lora_B" in k}


def _atomic_torch_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> None:
    p = argparse.ArgumentParser(description="Full FastSFT Qwen2.5-1.5B SFT runner")
    p.add_argument("--model", type=Path, default=Path("models/Qwen2.5-1.5B"))
    p.add_argument("--train-file", type=Path, default=Path("data/sft/train_50k.parquet"))
    p.add_argument("--val-file", type=Path, default=Path("data/sft/val_500.parquet"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/fastsft_qwen15b_1k"))
    p.add_argument("--profile", default="max_speed")
    p.add_argument("--checkpointing", choices=("none", "smart", "full"), default="smart")
    p.add_argument("--checkpoint-every-n", type=int, default=4)
    p.add_argument("--ce-mode", choices=("linear_chunked", "fused", "eager"), default="linear_chunked")
    p.add_argument("--ce-chunk-size", type=int, default=512)
    p.add_argument("--ce-recompute-logits", action="store_true")
    p.add_argument("--quantization", choices=("none", "nf4", "int8"), default="none")
    p.add_argument("--optimizer", choices=("adamw_fused", "adamw_8bit"), default="adamw_fused")
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=1536)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.0)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--no-shuffle", action="store_true")
    args = p.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    print(f"Loading tokenizer from {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    collator = CompletionOnlyCollator(pad_token_id=pad_id, pad_to_multiple_of=8)

    needed_examples = args.max_steps * args.grad_accum
    t_data = time.perf_counter()
    train_items, train_dropped = _load_examples(
        args.train_file,
        tokenizer,
        max_seq_len=args.max_seq_len,
        max_examples=needed_examples,
        shuffle=not args.no_shuffle,
        seed=args.seed,
    )
    train_batches = [collator([x]) for x in train_items]
    mean_train_len = sum(len(x["input_ids"]) for x in train_items) / max(1, len(train_items))
    print(
        f"Loaded {len(train_batches)} train examples (dropped {train_dropped} > {args.max_seq_len} tok, "
        f"mean_len={mean_train_len:.1f} tok) in {time.perf_counter() - t_data:.1f}s"
    )

    val_batches: list[dict[str, torch.Tensor]] = []
    val_dropped = 0
    if not args.skip_val and args.val_file.exists():
        val_items, val_dropped = _load_examples(
            args.val_file,
            tokenizer,
            max_seq_len=args.max_seq_len,
            max_examples=None,
            shuffle=False,
        )
        val_batches = [collator([x]) for x in val_items]
        mean_val_len = sum(len(x["input_ids"]) for x in val_items) / max(1, len(val_items))
        print(
            f"Loaded {len(val_batches)} val examples (dropped {val_dropped} > {args.max_seq_len} tok, "
            f"mean_len={mean_val_len:.1f} tok)"
        )

    trade = get_profile(
        args.profile,
        gradient_checkpointing=args.checkpointing,
        checkpoint_every_n=args.checkpoint_every_n,
        ce_mode=args.ce_mode,
        ce_chunk_size=args.ce_chunk_size,
        ce_recompute_logits=args.ce_recompute_logits,
        quantization=args.quantization,
        optimizer=args.optimizer,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        mixed_precision="bf16",
    )
    spec = ModelSpec(
        layers_attr="model.layers",
        lm_head_attr="lm_head",
        hidden_forward=lambda m, ids, mask: m.model(input_ids=ids, attention_mask=mask).last_hidden_state,
    )

    print(f"Loading model from {args.model} and patching with FastSFT...")
    model = AutoModelForCausalLM.from_pretrained(str(args.model), dtype=torch.bfloat16).to(device)
    model, patch_report = patch_model(model, trade, spec=spec)
    lm_head_w = get_lm_head_weight(model, spec)
    print(patch_report.summary())

    trainable = [p for p in model.parameters() if p.requires_grad]
    if trade.optimizer == "adamw_8bit":
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(trainable, lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, fused=True)

    (out_dir / "tradeoff_config.json").write_text(json.dumps(trade.to_dict(), indent=2), encoding="utf-8")
    run_cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_cfg["patch_report"] = patch_report.summary()
    run_cfg["train_examples"] = len(train_batches)
    run_cfg["train_dropped_overlength"] = train_dropped
    run_cfg["mean_train_len"] = round(mean_train_len, 2)
    run_cfg["val_examples"] = len(val_batches)
    run_cfg["val_dropped_overlength"] = val_dropped
    (out_dir / "run_config.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")

    start_step = 0
    prior_elapsed = 0.0
    total_tokens = 0
    total_valid_tokens = 0
    losses: list[float] = []
    eval_history: list[dict] = []
    best_eval_loss = float("inf")
    metrics_path = out_dir / "metrics.jsonl"

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["adapter"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
        total_tokens = int(ckpt.get("total_tokens", 0))
        total_valid_tokens = int(ckpt.get("total_valid_tokens", 0))
        losses = list(ckpt.get("losses", []))
        eval_history = list(ckpt.get("eval_history", []))
        best_eval_loss = float(ckpt.get("best_eval_loss", float("inf")))
        print(f"Resumed from {args.resume} at step {start_step}/{args.max_steps} (prior={prior_elapsed:.1f}s)")
    elif metrics_path.exists():
        metrics_path.unlink()

    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    run_start = time.perf_counter()
    print(
        f"Starting FastSFT full training: steps={start_step}->{args.max_steps}, eff_batch={args.grad_accum}, "
        f"ckpt={trade.gradient_checkpointing}(n={trade.checkpoint_every_n}), "
        f"ce={trade.ce_mode}(chunk={trade.ce_chunk_size}, recomp={trade.ce_recompute_logits}), "
        f"lr={args.lr}, warmup={args.warmup_steps}, min_lr_ratio={args.min_lr_ratio}",
        flush=True,
    )

    eval_wall_total = 0.0
    n_train = len(train_batches)

    for step in range(start_step, args.max_steps):
        lr = _cosine_lr(step, args.max_steps, args.warmup_steps, args.lr, args.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        step_loss = 0.0
        step_tokens = 0
        step_valid = 0
        step_t0 = time.perf_counter()

        for micro_idx in range(args.grad_accum):
            raw = train_batches[(step * args.grad_accum + micro_idx) % n_train]
            batch = {k: v.to(device, non_blocking=True) for k, v in raw.items()}
            step_tokens += int(batch["input_ids"].numel())
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                micro_loss, n_valid = _compute_loss(model, batch, trade, spec, lm_head_w)
                scaled_loss = micro_loss / args.grad_accum
            scaled_loss.backward()
            step_loss += float(scaled_loss.detach().item())
            step_valid += n_valid

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm).item())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        step_dt = time.perf_counter() - step_t0
        total_tokens += step_tokens
        total_valid_tokens += step_valid
        losses.append(step_loss)
        cur_step = step + 1
        train_elapsed = prior_elapsed + (time.perf_counter() - run_start) - eval_wall_total

        rec = {
            "step": cur_step,
            "loss": round(step_loss, 5),
            "lr": lr,
            "grad_norm": round(grad_norm, 4),
            "step_sec": round(step_dt, 3),
            "tokens": step_tokens,
            "valid_tokens": step_valid,
            "elapsed_sec": round(train_elapsed, 2),
        }
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if cur_step == 1 or cur_step % args.log_every == 0 or cur_step == args.max_steps:
            alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            resv_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
            avg_s = train_elapsed / cur_step
            tps = total_tokens / max(train_elapsed, 1e-6)
            eta_min = (args.max_steps - cur_step) * avg_s / 60.0
            print(
                f"[step {cur_step:4d}/{args.max_steps}] loss={step_loss:.4f} | gnorm={grad_norm:.3f} | "
                f"lr={lr:.2e} | {step_dt:.2f}s/step (avg {avg_s:.2f}s) | {tps:,.0f} tok/s | "
                f"vram={alloc_gb:.2f}/{resv_gb:.2f} GB | ETA={eta_min:.1f}m",
                flush=True,
            )

        do_eval = val_batches and args.eval_every > 0 and (cur_step % args.eval_every == 0 or cur_step == args.max_steps)
        if do_eval:
            ev_loss, ev_sec = _evaluate(model, val_batches, trade, spec, lm_head_w, device)
            eval_wall_total += ev_sec
            ev_rec = {"step": cur_step, "eval_loss": round(ev_loss, 5), "eval_sec": round(ev_sec, 2)}
            eval_history.append(ev_rec)
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev_rec) + "\n")
            print(
                f"  >>> [EVAL step {cur_step:4d}] val_500 eval_loss={ev_loss:.5f} ({ev_sec:.1f}s)",
                flush=True,
            )
            if ev_loss < best_eval_loss:
                best_eval_loss = ev_loss
                _atomic_torch_save(
                    {"step": cur_step, "eval_loss": ev_loss, "adapter": _adapter_state(model), "tradeoff": trade.to_dict()},
                    out_dir / "adapter_best.pt",
                )
                print(f"  >>> Saved new best adapter (eval_loss={ev_loss:.5f})", flush=True)

        if args.save_every > 0 and (cur_step % args.save_every == 0 or cur_step == args.max_steps):
            adapter = _adapter_state(model)
            _atomic_torch_save(
                {"step": cur_step, "adapter": adapter, "tradeoff": trade.to_dict()},
                out_dir / f"adapter_step_{cur_step:04d}.pt",
            )
            _atomic_torch_save(
                {
                    "step": cur_step,
                    "adapter": adapter,
                    "optimizer": optimizer.state_dict(),
                    "elapsed_sec": prior_elapsed + (time.perf_counter() - run_start) - eval_wall_total,
                    "total_tokens": total_tokens,
                    "total_valid_tokens": total_valid_tokens,
                    "losses": losses,
                    "eval_history": eval_history,
                    "best_eval_loss": best_eval_loss,
                    "tradeoff": trade.to_dict(),
                },
                out_dir / "resume_state.pt",
            )
            print(f"  >>> Saved checkpoint adapter_step_{cur_step:04d}.pt & resume_state.pt", flush=True)

    torch.cuda.synchronize(device)
    total_train_sec = prior_elapsed + (time.perf_counter() - run_start) - eval_wall_total
    peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    peak_resv_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)

    _atomic_torch_save(
        {"step": args.max_steps, "adapter": _adapter_state(model), "tradeoff": trade.to_dict()},
        out_dir / "adapter_final.pt",
    )

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "model": str(args.model),
        "train_file": str(args.train_file),
        "val_file": str(args.val_file),
        "profile": trade.name,
        "checkpointing": f"{trade.gradient_checkpointing}(every_{trade.checkpoint_every_n})"
        if trade.gradient_checkpointing == "smart"
        else trade.gradient_checkpointing,
        "ce_mode": trade.ce_mode,
        "ce_chunk_size": trade.ce_chunk_size,
        "ce_recompute_logits": trade.ce_recompute_logits,
        "precision": trade.mixed_precision,
        "optimizer": trade.optimizer,
        "lora_r": trade.lora_r,
        "lora_alpha": trade.lora_alpha,
        "steps": args.max_steps,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.grad_accum,
        "total_tokens": total_tokens,
        "total_valid_tokens": total_valid_tokens,
        "train_wall_sec": round(total_train_sec, 2),
        "eval_wall_sec": round(eval_wall_total, 2),
        "sec_per_step": round(total_train_sec / max(1, args.max_steps), 3),
        "tokens_per_sec": round(total_tokens / max(total_train_sec, 1e-6), 1),
        "peak_alloc_gb": round(peak_alloc_gb, 3),
        "peak_reserved_gb": round(peak_resv_gb, 3),
        "train_loss_mean": round(sum(losses) / max(1, len(losses)), 5),
        "train_loss_first": round(losses[0], 5) if losses else None,
        "train_loss_last_10": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 5),
        "best_eval_loss": round(best_eval_loss, 5) if eval_history else None,
        "eval_history": eval_history,
        "unsloth_archived_ref": UNSLOTH_PILOT_REF,
        "speedup_vs_unsloth": round(UNSLOTH_PILOT_REF["sec_per_step"] / (total_train_sec / max(1, args.max_steps)), 3),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== FASTSFT FULL TRAINING SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
