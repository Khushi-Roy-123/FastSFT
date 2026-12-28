#!/usr/bin/env python3
"""Steps 3–6 (v2): Clean, math-safe dedup/quarantine, SFT formatting, and leakage-free splits."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mathllm import PROJECT_DIR
from mathllm.dedup import SOURCE_PRIORITY, compute_ranking_columns, deduplicate_and_quarantine, sort_ranked
from mathllm.math_text import (
    EOS_TOKEN,
    answers_equivalent,
    classify_and_extract,
    extract_last_valid_boxed,
    file_sha256,
    find_all_boxed,
    format_sft_prompt,
    format_sft_response,
    norm_answer_str,
    norm_math_safe,
    norm_ws,
    normalize_text,
    strip_trailing_empty_boxed,
)

RAW_DIR = PROJECT_DIR / "data" / "raw" / "NuminaMath-CoT" / "data"
CLEANED_DIR, DEDUPED_DIR = PROJECT_DIR / "data" / "cleaned", PROJECT_DIR / "data" / "deduped"
QUARANTINE_DIR, SFT_DIR, REPORT_DIR = PROJECT_DIR / "data" / "quarantined", PROJECT_DIR / "data" / "sft", PROJECT_DIR / "data" / "reports"

RE_PROMPT_PREFIX = re.compile(r"^\s*(?:problem|question)\s*:\s*", re.IGNORECASE)
RE_CJK = re.compile(r"[\u4e00-\u9fff]")
RE_MEDIA = re.compile(r"\[asy\]|\\includegraphics|<img\b|https?://", re.IGNORECASE)
RE_DIAGRAM_REF = re.compile(
    r"\b(?:as shown in the figure|in the figure below|in the diagram below|"
    r"diagram shown|shown in the diagram|shown in the figure|figure below|figure above)\b",
    re.IGNORECASE,
)


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["source"] = out["source"].fillna("unknown").astype(str).str.strip()
    out["problem"] = out["problem"].map(normalize_text).map(lambda s: RE_PROMPT_PREFIX.sub("", s).strip())
    out["solution"] = out["solution"].map(normalize_text)
    return out


def _add_sft_fields(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["prompt"] = out["problem"].map(format_sft_prompt)
    out["response"] = out["solution"].map(lambda s: format_sft_response(s, EOS_TOKEN))
    out["text"] = out["prompt"] + out["response"]
    return out


def _stratified_idx(df: pd.DataFrame, target: int, rng: np.random.Generator) -> list[int]:
    counts = df["source"].value_counts()
    alloc = {k: max(1, int(round(target * c / len(df)))) for k, c in counts.items()}
    alloc[counts.index[0]] += target - sum(alloc.values())
    return [i for k, n in alloc.items() for i in rng.choice(df.index[df["source"] == k].to_numpy(), min(n, int(counts[k])), replace=False).tolist()]


def _keys(df: pd.DataFrame) -> tuple[set[str], set[str]]:
    return set(df["problem"].map(norm_ws)), set(df["problem"].map(norm_math_safe))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--val-pilot-size", type=int, default=500)
    p.add_argument("--subset-size", type=int, default=50000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    for d in (CLEANED_DIR, DEDUPED_DIR, QUARANTINE_DIR, SFT_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    df_train = _clean_frame(pq.read_table(sorted(RAW_DIR.glob("train-*.parquet")), columns=["source", "problem", "solution"]).to_pandas())
    df_test = _clean_frame(pq.read_table(sorted(RAW_DIR.glob("test-*.parquet")), columns=["source", "problem", "solution"]).to_pandas())
    raw_train_n, raw_test_n = len(df_train), len(df_test)

    prob, sol = df_train["problem"], df_train["solution"]
    keep, drops = pd.Series(True, index=df_train.index), {}
    for name, bad in (
        ("empty_problem_or_sol", (prob.str.len() == 0) | (sol.str.len() == 0)),
        ("utf8_replacement_char", prob.str.contains("\ufffd", regex=False) | sol.str.contains("\ufffd", regex=False)),
        ("short_problem_lt15", prob.str.len() < 15),
        ("short_solution_lt50", sol.str.len() < 50),
        ("long_problem_gt4000", prob.str.len() > 4000),
        ("long_solution_gt8000", sol.str.len() > 8000),
        ("cjk_characters", prob.str.contains(RE_CJK) | sol.str.contains(RE_CJK)),
        ("media_asy_or_url", prob.str.contains(RE_MEDIA) | sol.str.contains(RE_MEDIA)),
        ("diagram_reference", prob.str.contains(RE_DIAGRAM_REF)),
    ):
        drops[name] = int((keep & bad).sum())
        keep &= ~bad

    df_clean = df_train[keep].copy().reset_index(drop=True)
    cls = [classify_and_extract(p_, s_) for p_, s_ in zip(df_clean["problem"], df_clean["solution"])]
    df_clean["answer_type"], df_clean["final_answer"], df_clean["_boxed_pos"], df_clean["solution"] = zip(*cls)
    df_clean["prob_chars"], df_clean["sol_chars"] = df_clean["problem"].str.len(), df_clean["solution"].str.len()
    too_short = df_clean["sol_chars"] < 50
    drops["short_after_empty_box_strip"] = int(too_short.sum())
    df_clean = df_clean[~too_short].reset_index(drop=True)

    cols = ["source", "problem", "solution", "answer_type", "final_answer", "prob_chars", "sol_chars"]
    df_clean[cols].to_parquet(CLEANED_DIR / "numinamath_cot_cleaned.parquet", index=False, compression="zstd")

    te_cls = [classify_and_extract(p_, s_) for p_, s_ in zip(df_test["problem"], df_test["solution"])]
    df_test["answer_type"], df_test["final_answer"] = [c[0] for c in te_cls], [c[1] for c in te_cls]

    df_dedup, df_quar, dedup_stats = deduplicate_and_quarantine(df_clean, *_keys(df_test))
    df_dedup[cols].to_parquet(DEDUPED_DIR / "numinamath_cot_deduped.parquet", index=False, compression="zstd")
    q_path = QUARANTINE_DIR / "conflicting_duplicates.parquet"
    df_quar[cols + ["conflict_group_id", "conflicting_answers"]].to_parquet(q_path, index=False, compression="zstd")

    rng = np.random.default_rng(args.seed)
    pool, sft_test = _add_sft_fields(df_dedup), _add_sft_fields(df_test)
    val_mask = np.zeros(len(pool), dtype=bool)
    val_mask[_stratified_idx(pool, args.val_size, rng)] = True
    df_val = pool[val_mask].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    df_tr = pool[~val_mask].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    df_v500 = df_val.loc[_stratified_idx(df_val, args.val_pilot_size, rng)].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    df_t50 = df_tr.loc[_stratified_idx(df_tr, args.subset_size, rng)].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    (tr_ws, tr_s), (t50_ws, t50_s), (va_ws, va_s), (_, v500_s), (te_ws, te_s) = map(_keys, (df_tr, df_t50, df_val, df_v500, sft_test))
    leaks = {
        "train_val_ws": len(tr_ws & va_ws), "train_val_math_safe": len(tr_s & va_s),
        "train_test_ws": len(tr_ws & te_ws), "train_test_math_safe": len(tr_s & te_s),
        "val_test_ws": len(va_ws & te_ws), "val_test_math_safe": len(va_s & te_s),
        "train_50k_val_ws": len(t50_ws & va_ws), "train_50k_val_math_safe": len(t50_s & va_s),
        "train_50k_test_ws": len(t50_ws & te_ws), "train_50k_test_math_safe": len(t50_s & te_s),
        "train_50k_outside_train": len(t50_s - tr_s), "val_500_outside_val": len(v500_s - va_s),
        "train_internal_dup_math_safe": int(df_tr["problem"].map(norm_math_safe).duplicated().sum()),
        "val_internal_dup_math_safe": int(df_val["problem"].map(norm_math_safe).duplicated().sum()),
    }
    assert all(v == 0 for v in leaks.values()), f"Leakage check failed: {leaks}"

    sft_cols = ["source", "answer_type", "problem", "solution", "final_answer", "prompt", "response", "text"]
    splits = {"train": df_tr, "train_50k": df_t50, "val": df_val, "val_500": df_v500, "test": sft_test}
    for name, frame in splits.items():
        frame[sft_cols].to_parquet(SFT_DIR / f"{name}.parquet", index=False, compression="zstd")
    for name in ("val", "val_500", "test"):
        splits[name][sft_cols].to_json(SFT_DIR / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)

    summary = {
        "pipeline_version": "v2_remediated", "raw_train_count": raw_train_n, "raw_test_count": raw_test_n,
        "step3_filter_drops": drops, "step3_cleaned_count": len(df_clean),
        "step4_dedup_and_quarantine": dedup_stats, "step4_deduped_count": len(df_dedup),
        "step4_quarantined_path": str(q_path), "cross_split_leakage_checks": leaks, "seed": args.seed,
        "step6_splits": {
            n: {"count": len(f), "sha256": file_sha256(SFT_DIR / f"{n}.parquet"),
                "answer_types": {k: int(v) for k, v in f["answer_type"].value_counts().items()}}
            for n, f in splits.items()
        },
    }
    (REPORT_DIR / "02_pipeline_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Done: train={len(df_tr):,}, train_50k={len(df_t50):,}, val={len(df_val):,}, val_500={len(df_v500):,}, test={len(sft_test):,}, quar={len(df_quar):,}")


if __name__ == "__main__":
    main()
