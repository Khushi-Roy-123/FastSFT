#!/usr/bin/env python3
"""Download & format MATH-500 and GSM8K test splits into the project's SFT eval JSONL schema.

Outputs (under data/external/):
  - math500_test.jsonl  (500 rows, HuggingFaceH4/MATH-500 test)
  - gsm8k_test.jsonl    (1,319 rows, openai/gsm8k main test)
Also writes contamination_report.json checking overlap against data/sft/train_50k.parquet and train.parquet.
"""

import importlib.util
import json
import re
import sys
from pathlib import Path

from datasets import load_dataset

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_DIR / "data" / "external"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_pipe():
    spec = importlib.util.spec_from_file_location(
        "pipe_mod", PROJECT_DIR / "scripts" / "02_clean_dedup_format_split.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pipe_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _extract_gsm8k_answer(ans_text: str) -> str:
    m = re.search(r"####\s*(.+?)\s*$", ans_text)
    if not m:
        raise ValueError(f"Could not parse GSM8K final answer from: {ans_text[-80:]!r}")
    return m.group(1).strip().replace(",", "")


def main():
    pipe = _load_pipe()

    print("Loading HuggingFaceH4/MATH-500 (test)...")
    ds_math = load_dataset("HuggingFaceH4/MATH-500", split="test")
    math_rows = []
    for r in ds_math:
        prob = pipe.normalize_text(r["problem"])
        ans = str(r["answer"]).strip()
        src = f"math500_L{r['level']}" if "level" in r else "math500"
        math_rows.append(
            {
                "source": src,
                "answer_type": "boxed",
                "problem": prob,
                "final_answer": ans,
                "prompt": pipe.format_sft_prompt(prob),
            }
        )
    math_path = OUT_DIR / "math500_test.jsonl"
    _write_jsonl(math_path, math_rows)
    print(f"Saved {len(math_rows)} rows -> {math_path}")

    print("Loading openai/gsm8k (main, test)...")
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_rows = []
    for r in ds_gsm:
        prob = pipe.normalize_text(r["question"])
        ans = _extract_gsm8k_answer(r["answer"])
        gsm_rows.append(
            {
                "source": "gsm8k_test",
                "answer_type": "boxed",
                "problem": prob,
                "final_answer": ans,
                "prompt": pipe.format_sft_prompt(prob),
            }
        )
    gsm_path = OUT_DIR / "gsm8k_test.jsonl"
    _write_jsonl(gsm_path, gsm_rows)
    print(f"Saved {len(gsm_rows)} rows -> {gsm_path}")

    # Contamination check against train_50k and full train (norm_ws & norm_math_safe)
    import pyarrow.parquet as pq

    print("Running contamination checks against train_50k.parquet and train.parquet...")
    t50_probs = pq.read_table(PROJECT_DIR / "data" / "sft" / "train_50k.parquet", columns=["problem"])["problem"].to_pylist()
    tfull_probs = pq.read_table(PROJECT_DIR / "data" / "sft" / "train.parquet", columns=["problem"])["problem"].to_pylist()

    t50_ws = {pipe.norm_ws(p) for p in t50_probs}
    t50_safe = {pipe.norm_math_safe(p) for p in t50_probs}
    tfull_ws = {pipe.norm_ws(p) for p in tfull_probs}
    tfull_safe = {pipe.norm_math_safe(p) for p in tfull_probs}

    def check(name: str, rows: list[dict]) -> dict:
        ws = [pipe.norm_ws(r["problem"]) for r in rows]
        sf = [pipe.norm_math_safe(r["problem"]) for r in rows]
        return {
            "count": len(rows),
            "overlap_train_50k_ws": sum(x in t50_ws for x in ws),
            "overlap_train_50k_math_safe": sum(x in t50_safe for x in sf),
            "overlap_train_full_ws": sum(x in tfull_ws for x in ws),
            "overlap_train_full_math_safe": sum(x in tfull_safe for x in sf),
        }

    report = {
        "math500_test": check("math500_test", math_rows),
        "gsm8k_test": check("gsm8k_test", gsm_rows),
    }
    rep_path = OUT_DIR / "contamination_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Contamination report:\n" + json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
