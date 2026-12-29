#!/usr/bin/env python3
"""Multi-GPU NCCL scaling benchmark for FastSFT (DDP / FSDP).

Usage on a multi-GPU node:
    torchrun --nproc_per_node=2 benchmarks/bench_distributed.py --strategy ddp
    torchrun --nproc_per_node=4 benchmarks/bench_distributed.py --strategy fsdp --sharding full_shard

Single-GPU baseline:
    python benchmarks/bench_distributed.py --strategy none --output benchmarks/results/dist_1gpu.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist

from examples.custom_llama import CustomDecoderLM, CustomLMConfig
from fastsft import (
    DistributedConfig,
    SFTTrainer,
    TrainConfig,
    cleanup_distributed,
    get_profile,
    init_distributed,
    is_main_process,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", choices=["none", "ddp", "fsdp"], default="none")
    p.add_argument("--sharding", choices=["full_shard", "shard_grad_op", "no_shard"], default="full_shard")
    p.add_argument("--profile", default="balanced")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--num-layers", type=int, default=12)
    p.add_argument("--hidden-size", type=int, default=1024)
    p.add_argument("--vocab-size", type=int, default=64000)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    rank, local_rank, world_size = init_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    trade = get_profile(args.profile)
    mcfg = CustomLMConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        intermediate_size=int(args.hidden_size * 2.75),
        num_layers=args.num_layers,
        num_heads=max(1, args.hidden_size // 64),
        num_kv_heads=max(1, args.hidden_size // 256),
        max_seq_len=args.seq_len,
        use_fast_rope=trade.rope_kernel,
        rope_inplace=trade.rope_inplace,
    )
    torch.manual_seed(42 + rank)
    model = CustomDecoderLM(mcfg).to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)

    input_ids = torch.randint(0, args.vocab_size, (args.batch_size, args.seq_len), device=device)
    labels = input_ids.clone()
    labels[:, : args.seq_len // 4] = -100
    batch = {"input_ids": input_ids, "labels": labels, "attention_mask": torch.ones_like(input_ids)}

    dist_cfg = DistributedConfig(
        strategy=args.strategy if world_size > 1 else "none",
        sharding_strategy=args.sharding,
        mixed_precision=trade.mixed_precision,
    )

    trainer = SFTTrainer(
        model,
        tradeoff=trade,
        train_cfg=TrainConfig(
            max_steps=args.warmup + args.steps,
            grad_accum_steps=args.grad_accum,
            warmup_steps=1,
            log_every=args.warmup + args.steps + 1,
        ),
        distributed=dist_cfg,
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    if dist.is_initialized():
        dist.barrier()

    # Warmup steps excluded from steady-state scaling measurement
    trainer.train_cfg.max_steps = args.warmup
    trainer.train([batch])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if dist.is_initialized():
        dist.barrier()

    trainer.train_cfg.max_steps = args.steps
    t0 = time.perf_counter()
    res = trainer.train([batch])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if dist.is_initialized():
        dist.barrier()
    wall = time.perf_counter() - t0

    local_tokens = args.batch_size * args.seq_len * args.grad_accum * args.steps
    global_tokens = local_tokens * world_size
    peak_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0

    # Reduce peak VRAM across ranks if distributed
    max_peak_gb = peak_gb
    if dist.is_initialized():
        t_v = torch.tensor([peak_gb], device=device, dtype=torch.float32)
        dist.all_reduce(t_v, op=dist.ReduceOp.MAX)
        max_peak_gb = float(t_v.item())

    if is_main_process():
        report = {
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "world_size": world_size,
            "strategy": dist_cfg.strategy,
            "sharding": args.sharding if dist_cfg.strategy == "fsdp" else None,
            "profile": args.profile,
            "batch_size_per_rank": args.batch_size,
            "seq_len": args.seq_len,
            "grad_accum": args.grad_accum,
            "steps_timed": args.steps,
            "wall_sec": round(wall, 3),
            "avg_step_ms": round(1000.0 * wall / args.steps, 2),
            "per_rank_tok_per_sec": round(local_tokens / max(wall, 1e-6), 1),
            "global_tok_per_sec": round(global_tokens / max(wall, 1e-6), 1),
            "max_peak_vram_gb": round(max_peak_gb, 3),
            "final_loss": res.final_loss,
        }
        print(json.dumps(report, indent=2))
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"Saved -> {args.output}")

    cleanup_distributed()


if __name__ == "__main__":
    main()
