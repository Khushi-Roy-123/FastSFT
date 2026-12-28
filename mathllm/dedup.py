"""Math-safe deduplication, solution ranking, and conflict quarantine (no majority voting)."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from mathllm.math_text import RE_EMPTY_BOXED_ANY, answers_equivalent, norm_answer_str, norm_math_safe, norm_ws

SOURCE_PRIORITY = {
    "math": 6, "amc_aime": 6, "gsm8k": 6, "olympiads": 5,
    "synthetic_math": 4, "synthetic_amc": 4, "cn_k12": 3, "orca_math": 2, "aops_forum": 1,
}
RE_RUBRIC_ARTIFACT = re.compile(
    r"(?:full score for this question|\.\.\.\s*\d+\s*points?|^\s*\(\d+\s*points?\))",
    re.IGNORECASE | re.MULTILINE,
)


def compute_ranking_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lexicographic rank: validity > cleanliness > length tier > |len-1200| > source_priority."""
    out = df.copy()
    atype = out["answer_type"]
    sol = out["solution"]
    sol_len = sol.str.len().to_numpy()
    out["_rank_validity"] = np.where(atype == "boxed", 2, np.where(atype == "proof", 1, 0)).astype(np.int8)
    no_rubric = (~sol.str.contains(RE_RUBRIC_ARTIFACT)).to_numpy().astype(np.int8)
    no_empty = (~sol.str.contains(RE_EMPTY_BOXED_ANY)).to_numpy().astype(np.int8)
    near_end = np.where((atype == "boxed").to_numpy() & ((sol_len - out["_boxed_pos"].to_numpy()) <= 250), 1, 0).astype(np.int8)
    out["_rank_clean"] = (no_rubric * 2 + no_empty + near_end + (sol_len >= 150).astype(np.int8)).astype(np.int8)
    out["_rank_len_tier"] = np.where((sol_len >= 400) & (sol_len <= 2500), 2, np.where((sol_len >= 200) & (sol_len <= 3500), 1, 0)).astype(np.int8)
    out["_rank_len_dist"] = np.abs(sol_len - 1200).astype(np.int32)
    out["_rank_source"] = out["source"].map(lambda s: SOURCE_PRIORITY.get(s, 0)).astype(np.int8)
    return out


def sort_ranked(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(
        by=["_rank_validity", "_rank_clean", "_rank_len_tier", "_rank_len_dist", "_rank_source"],
        ascending=[False, False, False, True, False],
        kind="mergesort",
    )


def deduplicate_and_quarantine(
    df_clean: pd.DataFrame,
    test_ws_set: set[str],
    test_safe_set: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    work = df_clean.copy()
    work["_p_ws"] = work["problem"].map(norm_ws)
    work["_p_safe"] = work["problem"].map(norm_math_safe)

    leak_mask = work["_p_ws"].isin(test_ws_set) | work["_p_safe"].isin(test_safe_set)
    leaked_rows = int(leak_mask.sum())
    work = work[~leak_mask].copy()

    before_exact = len(work)
    work["_sol_norm"] = work["solution"].map(norm_ws)
    work = work.drop_duplicates(subset=["_p_ws", "_sol_norm"], keep="first")
    dropped_exact = before_exact - len(work)

    dup_mask = work.duplicated(subset=["_p_safe"], keep=False)
    df_unique, df_dups = work[~dup_mask].copy(), work[dup_mask].copy()

    stats = {
        "leaked_vs_test_removed": leaked_rows,
        "exact_problem_solution_dups_removed": dropped_exact,
        "duplicate_groups_total": 0, "duplicate_rows_total": int(len(df_dups)),
        "agreed_string_groups": 0, "equiv_resolved_via_math": 0, "proof_or_unboxed_groups": 0,
        "quarantined_conflict_groups": 0, "quarantined_rows": 0, "duplicate_rows_collapsed": 0,
    }
    eq_cache, kept_idx, quarantine_rows = {}, [], []
    if not df_dups.empty:
        df_dups = compute_ranking_columns(df_dups)
        for gid, (_, grp) in enumerate(df_dups.groupby("_p_safe", sort=False)):
            stats["duplicate_groups_total"] += 1
            boxed = [a for a in grp["final_answer"].tolist() if isinstance(a, str) and a.strip()]
            if not boxed:
                stats["proof_or_unboxed_groups"] += 1
                kept_idx.append(sort_ranked(grp).index[0])
                continue
            uniq = list({norm_answer_str(a): a for a in boxed}.values())
            if len(uniq) == 1 or all(answers_equivalent(uniq[0], x, cache=eq_cache) for x in uniq[1:]):
                stats["agreed_string_groups" if len(uniq) == 1 else "equiv_resolved_via_math"] += 1
                kept_idx.append(sort_ranked(grp).index[0])
            else:
                stats["quarantined_conflict_groups"] += 1
                q = grp.copy()
                q["conflict_group_id"] = gid
                q["conflicting_answers"] = json.dumps(uniq, ensure_ascii=False)
                quarantine_rows.append(q)

    df_kept = df_dups.loc[kept_idx].copy() if kept_idx else df_dups.iloc[0:0].copy()
    stats["duplicate_rows_collapsed"] = int(len(df_dups) - len(df_kept) - sum(len(q) for q in quarantine_rows))
    df_dedup = pd.concat([df_unique, df_kept], ignore_index=True)
    if quarantine_rows:
        df_quarantine = pd.concat(quarantine_rows, ignore_index=True)
        stats["quarantined_rows"] = int(len(df_quarantine))
    else:
        df_quarantine = df_clean.iloc[0:0].copy()
        df_quarantine["conflict_group_id"] = pd.Series(dtype="int64")
        df_quarantine["conflicting_answers"] = pd.Series(dtype="str")
    return df_dedup, df_quarantine, stats
