#!/usr/bin/env python3
"""Fast adapter-only evaluator (skips base re-run). Works for LoRA, QDoRA, and DoRA adapters."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _load_bench():
    spec = importlib.util.spec_from_file_location("bench_mod", PROJECT_DIR / "scripts" / "04_benchmark_base_vs_sft.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _compare_paired(new_preds: list[dict], ref_path: Path, bench) -> dict:
    ref_rows = [json.loads(l) for l in ref_path.read_text().splitlines() if l.strip()]
    ref_map = {r["index"]: r for r in ref_rows}
    new_map = {r["index"]: r for r in new_preds}
    keys = sorted(set(ref_map) & set(new_map))
    out = {}
    for metric in ("correct_strict", "correct_norm"):
        both = sum(new_map[k][metric] and ref_map[k][metric] for k in keys)
        new_only = sum(new_map[k][metric] and not ref_map[k][metric] for k in keys)
        ref_only = sum(not new_map[k][metric] and ref_map[k][metric] for k in keys)
        out[metric] = {
            "n": len(keys),
            "new_only": new_only,
            "ref_only": ref_only,
            "both": both,
            "neither": len(keys) - both - new_only - ref_only,
            "delta_pp": round(100.0 * (new_only - ref_only) / len(keys), 2) if keys else 0.0,
            "delta_ci95_pp": list(bench.paired_diff_ci(new_only, ref_only, len(keys))),
            "mcnemar_p": bench.mcnemar_exact_p(new_only, ref_only),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", type=Path, default=PROJECT_DIR / "models" / "Qwen2.5-1.5B")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--eval-file", type=Path, default=PROJECT_DIR / "data" / "external" / "math500_test.jsonl")
    p.add_argument("--backend", choices=["hf", "unsloth"], default="hf")
    p.add_argument("--load-in-4bit", action="store_true", help="For hf backend: load base in 4-bit NF4 (QDoRA/QLoRA)")
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--compare-to", type=Path, default=None, help="Optional reference sft_predictions.jsonl")
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--out-root", type=Path, default=PROJECT_DIR / "outputs" / "benchmarks")
    args = p.parse_args()

    bench = _load_bench()
    pipe = bench._load_pipeline_helpers()
    rows = bench.load_eval_rows(args.eval_file, max_samples=args.max_samples, boxed_only=True)
    out_dir = bench.make_out_dir(args.out_root, args.run_name)

    if args.backend == "unsloth":
        from unsloth import FastLanguageModel
        import torch
        from peft import PeftModel

        base, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(args.base_model),
            max_seq_length=args.max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )
        model = PeftModel.from_pretrained(base, str(args.adapter))
        FastLanguageModel.for_inference(model)
    else:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(str(args.base_model))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        kw = {"device_map": {"": 0}, "low_cpu_mem_usage": True}
        if args.load_in_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            kw["dtype"] = torch.bfloat16
        else:
            kw["dtype"] = torch.bfloat16
        try:
            base = AutoModelForCausalLM.from_pretrained(str(args.base_model), **kw)
        except TypeError:
            kw["torch_dtype"] = kw.pop("dtype")
            base = AutoModelForCausalLM.from_pretrained(str(args.base_model), **kw)
        model = PeftModel.from_pretrained(base, str(args.adapter))
        model.eval()

    torch.cuda.reset_peak_memory_stats()
    preds, summary = bench.evaluate_model(
        model, tokenizer, rows, pipe, args.batch_size, args.max_new_tokens, args.run_name, out_dir / "sft_predictions.partial.jsonl"
    )
    summary["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    summary["adapter"] = str(args.adapter)
    summary["eval_file"] = str(args.eval_file)
    summary["backend"] = args.backend
    summary["load_in_4bit"] = bool(args.load_in_4bit or args.backend == "unsloth")
    summary["max_new_tokens"] = args.max_new_tokens
    if args.compare_to:
        summary["paired_vs_ref"] = {"ref": str(args.compare_to), **_compare_paired(preds, args.compare_to, bench)}

    bench.write_jsonl(out_dir / "sft_predictions.jsonl", preds)
    (out_dir / "sft_predictions.partial.jsonl").unlink(missing_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
