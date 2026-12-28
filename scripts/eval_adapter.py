#!/usr/bin/env python3
"""Fast adapter-only evaluator (skips base re-run). Works for LoRA, QDoRA, and DoRA adapters."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mathllm import PROJECT_DIR
from mathllm.eval_core import evaluate_model, load_eval_rows, make_out_dir, write_jsonl
from mathllm.stats import compare_paired


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", type=Path, default=PROJECT_DIR / "models" / "Qwen2.5-1.5B")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--eval-file", type=Path, default=PROJECT_DIR / "data" / "external" / "math500_test.jsonl")
    p.add_argument("--backend", choices=["hf", "unsloth"], default="hf")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--compare-to", type=Path, default=None)
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--out-root", type=Path, default=PROJECT_DIR / "outputs" / "benchmarks")
    args = p.parse_args()

    rows = load_eval_rows(args.eval_file, max_samples=args.max_samples, boxed_only=True)
    out_dir = make_out_dir(args.out_root, args.run_name)

    if args.backend == "unsloth":
        from unsloth import FastLanguageModel
        import torch
        from peft import PeftModel
        base, tok = FastLanguageModel.from_pretrained(model_name=str(args.base_model), max_seq_length=args.max_seq_length, dtype=None, load_in_4bit=True)
        model = PeftModel.from_pretrained(base, str(args.adapter))
        FastLanguageModel.for_inference(model)
    else:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        tok = AutoTokenizer.from_pretrained(str(args.base_model))
        tok.pad_token = tok.eos_token if tok.pad_token is None else tok.pad_token
        kw = {"device_map": {"": 0}, "low_cpu_mem_usage": True, "dtype": torch.bfloat16}
        if args.load_in_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        try:
            base = AutoModelForCausalLM.from_pretrained(str(args.base_model), **kw)
        except TypeError:
            kw["torch_dtype"] = kw.pop("dtype")
            base = AutoModelForCausalLM.from_pretrained(str(args.base_model), **kw)
        model = PeftModel.from_pretrained(base, str(args.adapter)).eval()

    torch.cuda.reset_peak_memory_stats()
    preds, summary = evaluate_model(model, tok, rows, args.batch_size, args.max_new_tokens, args.run_name, out_dir / "sft_predictions.partial.jsonl")
    summary.update({"peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3), "adapter": str(args.adapter),
                    "eval_file": str(args.eval_file), "backend": args.backend,
                    "load_in_4bit": bool(args.load_in_4bit or args.backend == "unsloth"), "max_new_tokens": args.max_new_tokens})
    if args.compare_to:
        summary["paired_vs_ref"] = {"ref": str(args.compare_to), **compare_paired(preds, args.compare_to)}

    write_jsonl(out_dir / "sft_predictions.jsonl", preds)
    (out_dir / "sft_predictions.partial.jsonl").unlink(missing_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
