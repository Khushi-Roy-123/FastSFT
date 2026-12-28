#!/usr/bin/env python3
"""Side-by-side benchmark comparing base Qwen2.5-1.5B vs a LoRA adapter."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mathllm import PROJECT_DIR
from mathllm.eval_core import build_comparison, evaluate_model, load_eval_rows, make_out_dir, summarize_predictions, write_jsonl
from mathllm.math_text import answers_equivalent_normalized, normalize_answer_for_eval
from mathllm.stats import mcnemar_exact_p, paired_diff_ci, wilson_ci


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", type=Path, default=PROJECT_DIR / "models" / "Qwen2.5-1.5B")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--eval-file", type=Path, default=PROJECT_DIR / "data" / "sft" / "val.jsonl")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--include-non-boxed", action="store_true")
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--out-root", type=Path, default=PROJECT_DIR / "outputs" / "benchmarks")
    args = p.parse_args()

    if not (args.adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Invalid LoRA adapter directory: {args.adapter}")

    out_dir = make_out_dir(args.out_root, args.run_name)
    rows = load_eval_rows(args.eval_file, max_samples=args.max_samples, boxed_only=not args.include_non_boxed)

    # Import Unsloth FIRST
    from unsloth import FastLanguageModel
    import torch
    from peft import PeftModel

    base_model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(args.base_model), max_seq_length=args.max_seq_length, dtype=None, load_in_4bit=True
    )
    FastLanguageModel.for_inference(base_model)

    torch.cuda.reset_peak_memory_stats()
    base_preds, base_sum = evaluate_model(base_model, tokenizer, rows, args.batch_size, args.max_new_tokens, "base", out_dir / "base_predictions.partial.jsonl")
    base_sum["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    write_jsonl(out_dir / "base_predictions.jsonl", base_preds)
    (out_dir / "base_predictions.partial.jsonl").unlink(missing_ok=True)

    sft_model = PeftModel.from_pretrained(base_model, str(args.adapter))
    FastLanguageModel.for_inference(sft_model)

    torch.cuda.reset_peak_memory_stats()
    sft_preds, sft_sum = evaluate_model(sft_model, tokenizer, rows, args.batch_size, args.max_new_tokens, "sft", out_dir / "sft_predictions.partial.jsonl")
    sft_sum["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    write_jsonl(out_dir / "sft_predictions.jsonl", sft_preds)
    (out_dir / "sft_predictions.partial.jsonl").unlink(missing_ok=True)

    comp, md = build_comparison(base_preds, sft_preds, base_sum, sft_sum, args)
    (out_dir / "summary.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    (out_dir / "comparison.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
