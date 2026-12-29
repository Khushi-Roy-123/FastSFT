#!/usr/bin/env python3
"""Real end-to-end SFT benchmark running FastSFT directly on a local HF model + dataset.

Compares apples-to-apples against the archived Unsloth pilot_8gb_1k_v2 settings:
  bs=1, grad_accum=16, max_seq=1536, LoRA r=16/alpha=32, 4-bit NF4, completion-only loss.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fastsft import (
    CompletionOnlyCollator,
    ModelSpec,
    SFTTrainer,
    TrainConfig,
    get_profile,
)


def _load_real_batches(
    parquet_path: Path,
    tokenizer,
    num_batches: int,
    max_seq_len: int = 1536,
    batch_size: int = 1,
) -> list[dict[str, torch.Tensor]]:
    table = pq.read_table(parquet_path, columns=["prompt", "response"]).slice(0, num_batches * batch_size * 4)
    prompts = table["prompt"].to_pylist()
    responses = table["response"].to_pylist()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    items = []
    for p, r in zip(prompts, responses):
        p_ids = tokenizer(p, add_special_tokens=False)["input_ids"]
        r_ids = tokenizer(r, add_special_tokens=False)["input_ids"]
        if not r_ids or r_ids[-1] != eos_id:
            r_ids = r_ids + [eos_id]
        if len(p_ids) + len(r_ids) > max_seq_len:
            continue
        items.append({
            "input_ids": p_ids + r_ids,
            "labels": [-100] * len(p_ids) + r_ids,
        })
        if len(items) >= num_batches * batch_size:
            break

    collator = CompletionOnlyCollator(pad_token_id=pad_id, pad_to_multiple_of=8)
    return [collator(items[i : i + batch_size]) for i in range(0, len(items), batch_size)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("models/Qwen2.5-1.5B"))
    p.add_argument("--data", type=Path, default=Path("data/sft/train_50k.parquet"))
    p.add_argument("--profile", default="low_vram")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=1536)
    p.add_argument("--ce-chunk-size", type=int, default=512)
    p.add_argument("--output", type=Path, default=Path("benchmarks/results/real_hf_bench.json"))
    args = p.parse_args()

    print(f"Loading tokenizer & real data from {args.data}...")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model))
    total_micro = (args.warmup + args.steps) * args.grad_accum
    batches = _load_real_batches(args.data, tokenizer, num_batches=total_micro, max_seq_len=args.max_seq_len, batch_size=1)
    print(f"Prepared {len(batches)} real micro-batches (mean len={sum(b['input_ids'].shape[1] for b in batches)/len(batches):.1f} tok)")

    print(f"Loading model from {args.model} (bf16 -> patched with FastSFT profile={args.profile!r})...")
    model = AutoModelForCausalLM.from_pretrained(str(args.model), dtype=torch.bfloat16).cuda()

    trade = get_profile(args.profile, ce_chunk_size=args.ce_chunk_size, lora_r=16, lora_alpha=32)
    spec = ModelSpec(
        layers_attr="model.layers",
        lm_head_attr="lm_head",
        hidden_forward=lambda m, ids, mask: m.model(input_ids=ids, attention_mask=mask).last_hidden_state,
    )

    trainer = SFTTrainer(
        model,
        tradeoff=trade,
        train_cfg=TrainConfig(
            max_steps=args.warmup,
            grad_accum_steps=args.grad_accum,
            learning_rate=1.5e-4,
            warmup_steps=1,
            log_every=1,
        ),
        spec=spec,
        patch=True,
    )
    print(trainer.patch_report.summary())

    # Warmup step(s) (Triton JIT compilation happens here)
    print(f"Running {args.warmup} warmup step(s)...")
    trainer.train(batches[: args.warmup * args.grad_accum])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Timed steady-state steps
    print(f"Running {args.steps} timed real SFT steps (eff_batch={args.grad_accum})...")
    trainer.train_cfg.max_steps = args.steps
    trainer.train_cfg.warmup_steps = 0
    t0 = time.perf_counter()
    res = trainer.train(batches[args.warmup * args.grad_accum :])
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0

    peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_resv_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "model": str(args.model),
        "dataset": str(args.data),
        "profile": args.profile,
        "ce_chunk_size": args.ce_chunk_size,
        "steps": args.steps,
        "grad_accum": args.grad_accum,
        "total_tokens": res.total_tokens,
        "wall_sec": round(wall, 3),
        "sec_per_step": round(wall / args.steps, 3),
        "tokens_per_sec": round(res.total_tokens / max(wall, 1e-6), 1),
        "peak_alloc_gb": round(peak_alloc_gb, 3),
        "peak_reserved_gb": round(peak_resv_gb, 3),
        "first_loss": round(res.losses[0], 4),
        "last_loss": round(res.losses[-1], 4),
        "losses": [round(x, 4) for x in res.losses],
        "patch_report": trainer.patch_report.summary(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== REAL HF END-TO-END RESULT ===")
    print(json.dumps(report, indent=2))
    print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
