#!/usr/bin/env python3
"""Steps 1 & 2: Inspect downloaded datasets and analyze dataset quality."""

import json
import os
import re
import glob
from pathlib import Path
from collections import Counter

import pyarrow.parquet as pq
import pandas as pd

import sys

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "scripts"))
from importlib import import_module

_pipe = import_module("02_clean_dedup_format_split")
norm_ws = _pipe.norm_ws
norm_math_safe = _pipe.norm_math_safe
extract_last_valid_boxed = _pipe.extract_last_valid_boxed

RAW_DIR = PROJECT_DIR / "data" / "raw" / "NuminaMath-CoT" / "data"
REPORT_DIR = PROJECT_DIR / "data" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    train_files = sorted(RAW_DIR.glob("train-*.parquet"))
    test_files = sorted(RAW_DIR.glob("test-*.parquet"))

    if not train_files or not test_files:
        raise FileNotFoundError(f"Missing parquet files in {RAW_DIR}")

    print("=== STEP 1: INSPECT DOWNLOADED DATASETS ===")
    file_info = []
    for f in train_files + test_files:
        pf = pq.ParquetFile(f)
        info = {
            "file": f.name,
            "rows": pf.metadata.num_rows,
            "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
        }
        file_info.append(info)
        print(f"  {info['file']}: {info['rows']:,} rows ({info['size_mb']} MB)")

    schema_str = str(pq.ParquetFile(train_files[0]).schema_arrow)
    print("\nSchema:\n" + schema_str)

    # Load train and test columns
    df_train = pq.read_table(train_files, columns=["source", "problem", "solution"]).to_pandas()
    df_test = pq.read_table(test_files, columns=["source", "problem", "solution"]).to_pandas()

    # Check messages column alignment across first 20k train rows and all test rows
    msg_train_sample = pq.read_table(train_files[0]).slice(0, 20000).to_pandas()
    msg_test = pq.read_table(test_files).to_pandas()

    def check_messages(df_m):
        non_two = 0
        mismatch = 0
        for row in df_m.itertuples(index=False):
            ms = row.messages
            if len(ms) != 2:
                non_two += 1
            elif (
                ms[0]["role"] != "user"
                or ms[1]["role"] != "assistant"
                or ms[0]["content"] != row.problem
                or ms[1]["content"] != row.solution
            ):
                mismatch += 1
        return non_two, mismatch

    tr_nontwo, tr_mism = check_messages(msg_train_sample)
    te_nontwo, te_mism = check_messages(msg_test)
    print(f"\nMessages alignment (train sample 20k): non_2_turn={tr_nontwo}, mismatch={tr_mism}")
    print(f"Messages alignment (test all {len(msg_test)}): non_2_turn={te_nontwo}, mismatch={te_mism}")

    print("\n=== STEP 2: ANALYZE DATASET QUALITY ===")
    missing_train = {
        col: {
            "null": int(df_train[col].isna().sum()),
            "empty_ws": int((df_train[col].fillna("").astype(str).str.strip() == "").sum()),
        }
        for col in ["source", "problem", "solution"]
    }
    missing_test = {
        col: {
            "null": int(df_test[col].isna().sum()),
            "empty_ws": int((df_test[col].fillna("").astype(str).str.strip() == "").sum()),
        }
        for col in ["source", "problem", "solution"]
    }

    prob = df_train["problem"].fillna("")
    sol = df_train["solution"].fillna("")
    prob_len = prob.str.len()
    sol_len = sol.str.len()

    patterns = {
        "has_boxed": (sol, r"\\boxed\{"),
        "empty_boxed": (sol, r"\\boxed\{\s*\}"),
        "boxed_none_na": (sol, r"\\boxed\{\s*(?:none|n/?a|unknown|\?)\s*\}"),
        "boxed_proof": (sol, r"\\boxed\{\s*(?:proof|proven|q\.?e\.?d\.?)\s*\}"),
        "asy_in_problem": (prob, r"\[asy\]"),
        "asy_in_solution": (sol, r"\[asy\]"),
        "includegraphics_in_problem": (prob, r"\\includegraphics"),
        "img_tag_in_problem": (prob, r"<img\b"),
        "url_in_problem": (prob, r"https?://"),
        "diagram_ref_in_problem": (
            prob,
            r"\b(?:as shown in the figure|in the figure below|in the diagram below|"
            r"diagram shown|shown in the diagram|shown in the figure|figure below|figure above)\b",
        ),
        "cjk_in_problem": (prob, r"[\u4e00-\u9fff]"),
        "cjk_in_solution": (sol, r"[\u4e00-\u9fff]"),
        "replacement_char_prob": (prob, r"\ufffd"),
        "replacement_char_sol": (sol, r"\ufffd"),
        "prompt_prefix_artifact": (prob, r"^\s*(?:problem|question)\s*:"),
    }

    quality_counts = {}
    for name, (series, pat) in patterns.items():
        cnt = int(series.str.contains(pat, regex=True, case=False).sum())
        quality_counts[name] = cnt

    # Boxed extraction check (balanced valid final boxed)
    unbalanced_boxed = int(
        sol[sol.str.contains(r"\\boxed\{", regex=True)]
        .map(lambda s: extract_last_valid_boxed(s)[0] is None)
        .sum()
    )
    quality_counts["missing_valid_last_boxed_when_marker_present"] = unbalanced_boxed

    # Length outliers
    length_outliers = {
        "prob_lt_15_chars": int((prob_len < 15).sum()),
        "prob_lt_20_chars": int((prob_len < 20).sum()),
        "prob_gt_4000_chars": int((prob_len > 4000).sum()),
        "sol_lt_30_chars": int((sol_len < 30).sum()),
        "sol_lt_50_chars": int((sol_len < 50).sum()),
        "sol_gt_8000_chars": int((sol_len > 8000).sum()),
        "total_gt_6000_chars": int(((prob_len + sol_len) > 6000).sum()),
        "total_gt_8000_chars": int(((prob_len + sol_len) > 8000).sum()),
    }

    # Deduplication and train/test leakage signals (math-preserving normalization)
    p_norm = prob.map(norm_ws)
    p_safe = prob.map(norm_math_safe)
    te_norm = set(df_test["problem"].fillna("").map(norm_ws))
    te_safe = set(df_test["problem"].fillna("").map(norm_math_safe))

    dup_stats = {
        "train_exact_dup_problem_solution": int(df_train.duplicated(subset=["problem", "solution"]).sum()),
        "train_exact_dup_problem": int(prob.duplicated().sum()),
        "train_norm_ws_dup_problem": int(p_norm.duplicated().sum()),
        "train_norm_math_safe_dup_problem": int(p_safe.duplicated().sum()),
        "train_vs_test_exact_overlap_rows": int(prob.isin(set(df_test["problem"].fillna(""))).sum()),
        "train_vs_test_norm_ws_overlap_rows": int(p_norm.isin(te_norm).sum()),
        "train_vs_test_norm_math_safe_overlap_rows": int(p_safe.isin(te_safe).sum()),
        "unique_test_matched_exact": int(df_test["problem"].isin(set(prob)).sum()),
        "unique_test_matched_norm_math_safe": int(df_test["problem"].fillna("").map(norm_math_safe).isin(set(p_safe)).sum()),
        "test_self_norm_ws_dups": int(df_test["problem"].fillna("").map(norm_ws).duplicated().sum()),
    }

    # Per-source summary
    df_train["_prob_len"] = prob_len
    df_train["_sol_len"] = sol_len
    df_train["_has_valid_boxed"] = sol.map(lambda s: extract_last_valid_boxed(s)[0] is not None)
    df_train["_has_cjk"] = prob.str.contains(r"[\u4e00-\u9fff]", regex=True) | sol.str.contains(
        r"[\u4e00-\u9fff]", regex=True
    )
    df_train["_has_media"] = (
        prob.str.contains(r"\[asy\]|\\includegraphics|<img\b|https?://", regex=True, case=False)
        | sol.str.contains(r"\[asy\]|\\includegraphics|<img\b|https?://", regex=True, case=False)
    )

    per_source = {}
    for src, grp in df_train.groupby("source"):
        per_source[src] = {
            "count": int(len(grp)),
            "pct_of_train": round(100.0 * len(grp) / len(df_train), 2),
            "valid_boxed_pct": round(100.0 * grp["_has_valid_boxed"].mean(), 2),
            "cjk_count": int(grp["_has_cjk"].sum()),
            "media_count_prob_or_sol": int(grp["_has_media"].sum()),
            "median_prob_chars": float(grp["_prob_len"].median()),
            "median_sol_chars": float(grp["_sol_len"].median()),
            "p95_sol_chars": float(grp["_sol_len"].quantile(0.95)),
            "p99_sol_chars": float(grp["_sol_len"].quantile(0.99)),
        }
    per_source = dict(sorted(per_source.items(), key=lambda kv: -kv[1]["count"]))

    # Sample overlapping test/train problem
    overlap_samples = []
    matched_test = df_test[df_test["problem"].fillna("").map(norm_math_safe).isin(set(p_safe))]
    for _, r in matched_test.head(3).iterrows():
        overlap_samples.append({"source": r["source"], "problem_preview": r["problem"][:200]})

    # Samples of problematic rows
    bad_samples = {
        "short_solutions": [
            {"source": r["source"], "problem": r["problem"][:120], "solution": r["solution"]}
            for _, r in df_train[sol_len < 30].head(5).iterrows()
        ],
        "short_problems": [
            {"source": r["source"], "problem": r["problem"], "solution": r["solution"][:120]}
            for _, r in df_train[prob_len < 15].head(5).iterrows()
        ],
        "cjk_problems": [
            {"source": r["source"], "problem": r["problem"][:200]}
            for _, r in df_train[prob.str.contains(r"[\u4e00-\u9fff]", regex=True)].head(3).iterrows()
        ],
    }

    report = {
        "dataset_name": "project-numina/NuminaMath-CoT",
        "format": "Apache Parquet (Hugging Face datasets)",
        "license": "Apache-2.0",
        "splits": {
            "train": {"rows": int(len(df_train)), "shards": len(train_files)},
            "test": {"rows": int(len(df_test)), "shards": len(test_files)},
        },
        "files": file_info,
        "columns": ["source", "problem", "solution", "messages"],
        "messages_alignment": {
            "train_sample_20k": {"non_2_turn": tr_nontwo, "mismatch": tr_mism},
            "test_all": {"non_2_turn": te_nontwo, "mismatch": te_mism},
        },
        "missing_values": {"train": missing_train, "test": missing_test},
        "length_stats_chars": {
            "problem": {k: round(float(v), 1) for k, v in prob_len.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).items()},
            "solution": {k: round(float(v), 1) for k, v in sol_len.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).items()},
        },
        "quality_counts_train": quality_counts,
        "length_outliers_train": length_outliers,
        "duplication_and_leakage": dup_stats,
        "per_source_train": per_source,
        "test_source_counts": {k: int(v) for k, v in df_test["source"].value_counts().items()},
        "overlap_samples": overlap_samples,
        "problematic_samples": bad_samples,
    }

    out_path = REPORT_DIR / "01_inspection_and_quality.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved full report to {out_path}")

    print("\n--- Quality Counts (train) ---")
    for k, v in quality_counts.items():
        print(f"  {k}: {v:,} ({100.0 * v / len(df_train):.3f}%)")

    print("\n--- Length Outliers (train) ---")
    for k, v in length_outliers.items():
        print(f"  {k}: {v:,}")

    print("\n--- Duplication & Train/Test Leakage ---")
    for k, v in dup_stats.items():
        print(f"  {k}: {v:,}")

    print("\n--- Per-Source Breakdown ---")
    for src, stats in per_source.items():
        print(
            f"  {src:15s} n={stats['count']:7,d} ({stats['pct_of_train']:5.2f}%) "
            f"valid_boxed={stats['valid_boxed_pct']:6.2f}% cjk={stats['cjk_count']:4d} "
            f"media={stats['media_count_prob_or_sol']:4d} med_sol={int(stats['median_sol_chars']):4d}"
        )

    print("\n--- Sample Short Solutions ---")
    for s in bad_samples["short_solutions"][:3]:
        print(" ", s)
    print("\n--- Sample Train/Test Overlap ---")
    for s in overlap_samples:
        print(" ", s)


if __name__ == "__main__":
    main()
