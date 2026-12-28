#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into base Qwen2.5-1.5B in bf16 and verify output weights."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mathllm import PROJECT_DIR
from mathllm.sft_utils import validate_local_model_dir


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", type=Path, default=PROJECT_DIR / "models" / "Qwen2.5-1.5B")
    p.add_argument("--adapter", type=Path, default=PROJECT_DIR / "outputs/runs/grpo_1ep_sft_250/checkpoints/checkpoint-200")
    p.add_argument("--output", type=Path, default=PROJECT_DIR / "outputs/merged/grpo200_bf16")
    args = p.parse_args()

    if args.output.exists() and (args.output / "config.json").is_file():
        ok, issues = validate_local_model_dir(args.output)
        if ok:
            print(f"Merged model already valid at {args.output}; skipping merge.")
            return
        raise RuntimeError(f"Existing output dir is invalid: {args.output} -> {issues}")

    print(f"Loading base model in bf16: {args.base_model}")
    kw = {"dtype": torch.bfloat16, "device_map": "cpu", "low_cpu_mem_usage": True}
    try:
        base = AutoModelForCausalLM.from_pretrained(str(args.base_model), **kw)
    except TypeError:
        kw["torch_dtype"] = kw.pop("dtype")
        base = AutoModelForCausalLM.from_pretrained(str(args.base_model), **kw)

    print(f"Merging adapter: {args.adapter}")
    merged = PeftModel.from_pretrained(base, str(args.adapter)).merge_and_unload()
    args.output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.output), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(args.base_model)).save_pretrained(str(args.output))

    ok, issues = validate_local_model_dir(args.output)
    if not ok:
        raise RuntimeError(f"Merged model validation failed: {issues}")
    total_gb = sum(f.stat().st_size for f in args.output.glob("*.safetensors")) / 1e9
    print(f"Merged and verified! Weights: {total_gb:.2f} GB -> {args.output}")


if __name__ == "__main__":
    main()
