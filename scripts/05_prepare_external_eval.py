#!/usr/bin/env python3
"""Download & format MATH-500 and GSM8K test splits into the project's SFT eval JSONL schema.

Outputs (under data/external/):
  - math500_test.jsonl  (500 rows, HuggingFaceH4/MATH-500 test)
  - gsm8k_test.jsonl    (1,319 rows, openai/gsm8k main test)
Also writes contamination_report.json checking overlap against data/sft/train_50k.parquet and train.parquet.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from datasets import load_dataset

from mathllm import PROJECT_DIR
from mathllm.eval_core import write_jsonl
from mathllm.math_text import format_sft_prompt, norm_math_safe, norm_ws, normalize_text

OUT_DIR = PROJECT_DIR / "data" / "external"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _extract_gsm8k_answer(ans_text: str) -> str:
    m = re.search(r"####\s*(.+?)\s*$", ans_text)
    if not m:
        raise ValueError(f"Could not parse GSM8K final answer from: {ans_text[-80:]!r}")
    return m.group(1).strip().replace(",", "")


def _check_contamination(rows: list[dict], t50_ws: set[str], t50_safe: set[str], tfull_ws: set[str], tfull_safe: set[str]) -> dict:
    ws = [norm_ws(r["problem"]) for r in rows]
    sf = [norm_math_safe(r["problem"]) for r in rows]
    return {
        "count": len(rows),
        "overlap_train_50k_ws": sum(x in t50_ws for x in ws),
        "overlap_train_50k_math_safe": sum(x in t50_safe for x in sf),
        "overlap_train_full_ws": sum(x in tfull_ws for x in ws),
        "overlap_train_full_math_safe": sum(x in tfull_safe for x in sf),
    }


def main() -> None:
    print("Loading HuggingFaceH4/MATH-500 (test)...")
    math_rows = [
        {
            "source": f"math500_L{r['level']}" if "level" in r else "math500",
            "answer_type": "boxed",
            "problem": (prob := normalize_text(r["problem"])),
            "final_answer": str(r["answer"]).strip(),
            "prompt": format_sft_prompt(prob),
        }
        for r in load_dataset("HuggingFaceH4/MATH-500", split="test")
    ]
    math_path = OUT_DIR / "math500_test.jsonl"
    write_jsonl(math_path, math_rows)
    print(f"Saved {len(math_rows)} rows -> {math_path}")

    print("Loading openai/gsm8k (main, test)...")
    gsm_rows = [
        {
            "source": "gsm8k_test",
            "answer_type": "boxed",
            "problem": (prob := normalize_text(r["question"])),
            "final_answer": _extract_gsm8k_answer(r["answer"]),
            "prompt": format_sft_prompt(prob),
        }
        for r in load_dataset("openai/gsm8k", "main", split="test")
    ]
    gsm_path = OUT_DIR / "gsm8k_test.jsonl"
    write_jsonl(gsm_path, gsm_rows)
    print(f"Saved {len(gsm_rows)} rows -> {gsm_path}")

    import pyarrow.parquet as pq

    print("Running contamination checks against train_50k.parquet and train.parquet...")
    t50_probs = pq.read_table(PROJECT_DIR / "data" / "sft" / "train_50k.parquet", columns=["problem"])["problem"].to_pylist()
    tfull_probs = pq.read_table(PROJECT_DIR / "data" / "sft" / "train.parquet", columns=["problem"])["problem"].to_pylist()

    sets = (
        {norm_ws(p) for p in t50_probs},
        {norm_math_safe(p) for p in t50_probs},
        {norm_ws(p) for p in tfull_probs},
        {norm_math_safe(p) for p in tfull_probs},
    )
    report = {
        "math500_test": _check_contamination(math_rows, *sets),
        "gsm8k_test": _check_contamination(gsm_rows, *sets),
    }
    rep_path = OUT_DIR / "contamination_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Contamination report:\n" + json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
