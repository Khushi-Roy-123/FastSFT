#!/usr/bin/env python3
"""End-to-end training benchmark: Eager PyTorch vs fastsft tradeoff profiles on a custom LM."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from examples.custom_llama import CustomDecoderLM, CustomLMConfig
from fastsft import SFTTrainer, TrainConfig, get_profile

OUT_DIR = Path(__file__).resolve().parent / "results"


def _run_profile(label: str, mcfg: CustomLMConfig, trade_name: str | None, batch: dict, steps: int = 12) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)

    is_eager = trade_name is None
    if is_eager:
        mcfg_run = CustomLMConfig(**{**mcfg.__dict__, "use_fast_rope": False, "rope_inplace": False})
        trade = get_profile("max_speed").with_overrides(
            name="eager_pytorch",
            use_triton=False,
            rmsnorm_kernel=False,
            swiglu_mode="eager",
            rope_kernel=False,
            rope_inplace=False,
            ce_mode="eager",
            fused_lora=False,
            gradient_checkpointing="none",
        )
    else:
        trade = get_profile(trade_name)
        mcfg_run = CustomLMConfig(**{**mcfg.__dict__, "use_fast_rope": trade.rope_kernel, "rope_inplace": trade.rope_inplace})

    model = CustomDecoderLM(mcfg_run).cuda().to(torch.bfloat16)
    trainer = SFTTrainer(
        model,
        tradeoff=trade,
        train_cfg=TrainConfig(max_steps=steps, warmup_steps=2, log_every=100, learning_rate=1e-4),
        patch=True,
    )
    # Warmup 2 steps excluded from steady-state measurement
    res = trainer.train([batch])
    del model, trainer
    torch.cuda.empty_cache()
    return {
        "profile": label,
        "tokens_per_sec": res.tokens_per_sec,
        "peak_vram_gb": res.peak_vram_gb,
        "elapsed_sec": res.elapsed_sec,
        "final_loss": res.final_loss,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Custom ~400M-param decoder LM with Qwen-sized vocab (64k) to showcase CE VRAM savings
    mcfg = CustomLMConfig(
        vocab_size=64000,
        hidden_size=1024,
        intermediate_size=2816,
        num_layers=12,
        num_heads=16,
        num_kv_heads=4,
        max_seq_len=1024,
    )
    B, S = 2, 1024
    input_ids = torch.randint(0, mcfg.vocab_size, (B, S), device="cuda")
    labels = input_ids.clone()
    labels[:, :256] = -100
    batch = {"input_ids": input_ids, "labels": labels, "attention_mask": torch.ones_like(input_ids)}

    rows = []
    for label, p in [
        ("eager_pytorch", None),
        ("max_speed", "max_speed"),
        ("balanced", "balanced"),
        ("low_vram", "low_vram"),
    ]:
        print(f"Running {label}...")
        try:
            r = _run_profile(label, mcfg, p, batch, steps=10)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            r = {"profile": label, "tokens_per_sec": "OOM", "peak_vram_gb": "OOM"}
        print(" ->", r)
        rows.append(r)

    out = OUT_DIR / "training_bench.json"
    out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "model_cfg": mcfg.__dict__, "batch": [B, S], "results": rows}, indent=2))
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
