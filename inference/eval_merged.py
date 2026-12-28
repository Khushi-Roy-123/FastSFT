#!/usr/bin/env python3
"""Evaluate a merged model (bf16, int8, or nf4) on MATH-500 for accuracy retention checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mathllm import PROJECT_DIR
from mathllm.eval_core import evaluate_model, load_eval_rows, make_out_dir, write_jsonl
from mathllm.stats import compare_paired


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=PROJECT_DIR / "outputs/merged/grpo200_bf16")
    p.add_argument("--precision", choices=["bf16", "int8", "nf4"], required=True)
    p.add_argument("--eval-file", type=Path, default=PROJECT_DIR / "data/external/math500_test.jsonl")
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--compare-to", type=Path, default=PROJECT_DIR / "outputs/benchmarks/ext_grpo200_math500/sft_predictions.jsonl")
    p.add_argument("--run-name", type=str, required=True)
    args = p.parse_args()

    out_dir = make_out_dir(PROJECT_DIR / "outputs/benchmarks", args.run_name)
    rows = load_eval_rows(args.eval_file, max_samples=args.max_samples, boxed_only=True)
    tok = AutoTokenizer.from_pretrained(str(args.model))
    tok.pad_token = tok.eos_token if tok.pad_token is None else tok.pad_token

    kw = {"device_map": {"": 0}, "low_cpu_mem_usage": True, "dtype": torch.bfloat16}
    if args.precision == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
        )
    elif args.precision == "int8":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(str(args.model), **kw).eval()
    except TypeError:
        kw["torch_dtype"] = kw.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(str(args.model), **kw).eval()

    torch.cuda.reset_peak_memory_stats()
    preds, summary = evaluate_model(model, tok, rows, args.batch_size, args.max_new_tokens, args.run_name, out_dir / "sft_predictions.partial.jsonl")
    summary.update({"peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3), "model": str(args.model), "precision": args.precision})
    if args.compare_to and args.compare_to.is_file():
        summary["paired_vs_ref"] = {"ref": str(args.compare_to), **compare_paired(preds, args.compare_to)}

    write_jsonl(out_dir / "sft_predictions.jsonl", preds)
    (out_dir / "sft_predictions.partial.jsonl").unlink(missing_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
