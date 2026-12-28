#!/usr/bin/env python3
"""
Steps 3, 4, 5, 6 (Remediated v2):
  3. Clean and normalize NuminaMath-CoT, classify answer_type (boxed / proof / unboxed_other),
     and preserve valid boxed, proof, and unboxed solutions.
  4. Deduplicate using math-preserving normalization, detect mathematical answer conflicts
     without majority-voting (quarantining unresolved conflicts), remove train/test leakage,
     and rank candidate solutions with source priority strictly as the final tie-breaker.
  5. Format prompt-response SFT examples suitable for Qwen2.5-1.5B base.
  6. Prepare stratified, leakage-free train / val / val_500 / test splits and train_50k subset.
"""

import argparse
import hashlib
import json
import re
import unicodedata
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sympy as sp

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw" / "NuminaMath-CoT" / "data"
CLEANED_DIR = PROJECT_DIR / "data" / "cleaned"
DEDUPED_DIR = PROJECT_DIR / "data" / "deduped"
QUARANTINE_DIR = PROJECT_DIR / "data" / "quarantined"
SFT_DIR = PROJECT_DIR / "data" / "sft"
REPORT_DIR = PROJECT_DIR / "data" / "reports"

EOS_TOKEN = "<|endoftext|>"

# Strictly the FINAL tie-breaker after validity, cleanliness, and moderate length.
SOURCE_PRIORITY = {
    "math": 6,
    "amc_aime": 6,
    "gsm8k": 6,
    "olympiads": 5,
    "synthetic_math": 4,
    "synthetic_amc": 4,
    "cn_k12": 3,
    "orca_math": 2,
    "aops_forum": 1,
}

# Text normalization regexes
RE_INVISIBLE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
RE_MULTI_NEWLINE = re.compile(r"\n{3,}")
RE_WS = re.compile(r"\s+")
RE_PROMPT_PREFIX = re.compile(r"^\s*(?:problem|question)\s*:\s*", re.IGNORECASE)

# Quality filtering regexes (NO mandatory \boxed{} filter)
RE_CJK = re.compile(r"[\u4e00-\u9fff]")
RE_MEDIA = re.compile(r"\[asy\]|\\includegraphics|<img\b|https?://", re.IGNORECASE)
RE_DIAGRAM_REF = re.compile(
    r"\b(?:as shown in the figure|in the figure below|in the diagram below|"
    r"diagram shown|shown in the diagram|shown in the figure|figure below|figure above)\b",
    re.IGNORECASE,
)
RE_INVALID_BOXED_CONTENT = re.compile(r"^(?:|none|n/?a|unknown|\?|proof|proven|q\.?e\.?d\.?)$", re.IGNORECASE)
RE_EMPTY_BOXED_ANY = re.compile(r"\\boxed\{\s*\}")
RE_TRAILING_EMPTY_BOXED = re.compile(
    r"(?:\n\s*|\s*)(?:\\\[\s*\\boxed\{\s*\}\s*\\\]|\\\(\s*\\boxed\{\s*\}\s*\\\)|\$\$\s*\\boxed\{\s*\}\s*\$\$|\$\s*\\boxed\{\s*\}\s*\$|\\boxed\{\s*\})\s*$"
)
RE_PROOF_PROBLEM = re.compile(r"\b(?:prove|show that|demonstrate that|verify that|establish that)\b", re.IGNORECASE)
RE_PROOF_SOLUTION_END = re.compile(
    r"(?:\\blacksquare|\\square|\bq\.?\s*e\.?\s*d\.?\b|hence proved|thus proved|completes the proof|this concludes the (?:proof|construction))",
    re.IGNORECASE,
)
RE_RUBRIC_ARTIFACT = re.compile(
    r"(?:full score for this question|\.\.\.\s*\d+\s*points?|^\s*\(\d+\s*points?\))",
    re.IGNORECASE | re.MULTILINE,
)

# Math-preserving normalization helpers
RE_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:?])")
RE_SPACE_AFTER_OPEN = re.compile(r"([(\[{])\s+")
RE_SPACE_BEFORE_CLOSE = re.compile(r"\s+([)\]}])")
RE_SPACE_AROUND_EQ = re.compile(r"\s*([,=<>])\s*")
RE_TRAILING_PROSE_PUNCT = re.compile(r"[.:]+$")

# Safe simple LaTeX-to-SymPy conversion patterns
RE_SIMPLE_FRAC = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
RE_SIMPLE_SQRT = re.compile(r"\\sqrt\{([^{}]+)\}")
RE_SAFE_NUM = re.compile(r"^-?\d+(?:\.\d+)?$")
RE_SAFE_SIMPLE_FRAC = re.compile(r"^-?\d+\s*/\s*-?\d+$")
RE_SAFE_SYMPY_CHARS = re.compile(r"^[0-9a-zA-Z+\-*/^().\s]+$")


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = RE_INVISIBLE.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = RE_MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def norm_ws(s: str) -> str:
    return RE_WS.sub(" ", s.lower()).strip()


def norm_math_safe(s: str) -> str:
    """Normalize formatting and LaTeX display delimiters while preserving math semantics.

    Preserves: '-', '+', '^', '_', '!', '*', '/', decimal points '.', parentheses,
    brackets, braces, variables, and digits.
    """
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFC", s).lower()
    # Unwrap pure math/display delimiters
    for tok in (r"\(", r"\)", r"\[", r"\]", "$$", "$", r"\left", r"\right", r"\displaystyle"):
        s = s.replace(tok, " ")
    # Canonicalize purely typographic / equivalent LaTeX commands
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace(r"\geqslant", r"\ge").replace(r"\geq", r"\ge")
    s = s.replace(r"\leqslant", r"\le").replace(r"\leq", r"\le")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*")
    s = s.replace(r"\,", " ").replace(r"\;", " ").replace(r"\:", " ").replace(r"\ ", " ").replace("~", " ")
    s = s.replace(r"\!", "")
    # Collapse whitespace and normalize spacing around non-operator delimiters/punctuation
    s = RE_WS.sub(" ", s).strip()
    s = RE_SPACE_BEFORE_PUNCT.sub(r"\1", s)
    s = RE_SPACE_AFTER_OPEN.sub(r"\1", s)
    s = RE_SPACE_BEFORE_CLOSE.sub(r"\1", s)
    s = RE_SPACE_AROUND_EQ.sub(r"\1", s)
    # Strip ONLY trailing sentence-ending periods/colons (never interior decimal points or '!')
    s = RE_TRAILING_PROSE_PUNCT.sub("", s).strip()
    return s


def find_all_boxed(text: str) -> list[tuple[str, int, int]]:
    """Return list of (content, start_idx, end_idx_exclusive) for all balanced \\boxed{...}."""
    results: list[tuple[str, int, int]] = []
    marker = r"\boxed{"
    pos = 0
    n = len(text)
    while True:
        idx = text.find(marker, pos)
        if idx == -1:
            break
        i = idx + len(marker)
        depth = 1
        while i < n and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            content = text[idx + len(marker) : i - 1].strip()
            results.append((content, idx, i))
            pos = i
        else:
            # Unbalanced opening \boxed{ — skip past marker so later valid boxes still work
            pos = idx + len(marker)
    return results


def extract_last_valid_boxed(text: str) -> tuple[str | None, int]:
    """Return (content, start_idx) for the last VALID balanced \\boxed{...}.

    Earlier empty/placeholder \\boxed{} expressions do NOT invalidate a later valid answer.
    """
    for content, start, _end in reversed(find_all_boxed(text)):
        cleaned = content.strip()
        if cleaned and not RE_INVALID_BOXED_CONTENT.match(cleaned):
            return cleaned, start
    return None, -1


def strip_trailing_empty_boxed(solution: str) -> str:
    """Remove spurious trailing empty \\boxed{} wrapper appended to proofs/constructions."""
    prev = None
    cur = solution
    while cur != prev:
        prev = cur
        cur = RE_TRAILING_EMPTY_BOXED.sub("", cur).rstrip()
    return cur


def classify_and_extract(problem: str, solution: str) -> tuple[str, str | None, int, str]:
    """Classify example into ('boxed' | 'proof' | 'unboxed_other') and return cleaned solution."""
    ans, pos = extract_last_valid_boxed(solution)
    if ans is not None:
        return "boxed", ans, pos, solution

    # No valid boxed answer — strip spurious trailing empty \boxed{} wrappers
    cleaned_sol = strip_trailing_empty_boxed(solution)
    tail = cleaned_sol[-300:] if len(cleaned_sol) > 300 else cleaned_sol
    if len(cleaned_sol) >= 100 and (RE_PROOF_PROBLEM.search(problem) or RE_PROOF_SOLUTION_END.search(tail)):
        return "proof", None, -1, cleaned_sol
    return "unboxed_other", None, -1, cleaned_sol


def norm_answer_str(ans: str) -> str:
    """Normalize final answer string for equivalence comparison."""
    if not isinstance(ans, str):
        return ""
    s = unicodedata.normalize("NFC", ans).strip().lower()
    for tok in (r"\left", r"\right", r"\displaystyle", "$", r"\(", r"\)", r"\[", r"\]"):
        s = s.replace(tok, "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace(r"\geqslant", r"\ge").replace(r"\geq", r"\ge")
    s = s.replace(r"\leqslant", r"\le").replace(r"\leq", r"\le")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*")
    s = s.replace(r"\,", "").replace(r"\;", "").replace(r"\:", "").replace(r"\ ", "")
    s = RE_WS.sub("", s)
    s = s.rstrip(".")
    return s


def _latex_to_sympy_expr(ans: str) -> sp.Expr | None:
    """Parse a short simple LaTeX math answer into a SymPy expression without eval()."""
    if not ans or len(ans) > 60:
        return None
    s = norm_answer_str(ans)
    if not s:
        return None
    # Fast exact numeric path
    if RE_SAFE_NUM.match(s):
        try:
            return sp.Rational(str(Fraction(s)))
        except Exception:
            return None
    if RE_SAFE_SIMPLE_FRAC.match(s):
        num_s, den_s = s.split("/", 1)
        try:
            den = int(den_s)
            if den == 0:
                return None
            return sp.Rational(int(num_s), den)
        except Exception:
            return None
    # Convert bounded nested \frac{a}{b} and \sqrt{a}
    s = s.replace(r"\pi", "pi")
    for _ in range(3):
        s_new = RE_SIMPLE_FRAC.sub(r"((\1)/(\2))", s)
        s_new = RE_SIMPLE_SQRT.sub(r"sqrt(\1)", s_new)
        if s_new == s:
            break
        s = s_new
    # Reject anything with remaining LaTeX commands, tuples, inequalities, prose, etc.
    if "\\" in s or not RE_SAFE_SYMPY_CHARS.match(s):
        return None
    # Insert implicit multiplication only for safe numeric-pi / numeric-sqrt / numeric-paren patterns
    s = re.sub(r"(\d)(pi|sqrt\()", r"\1*\2", s)
    s = re.sub(r"(\))(\d|pi|sqrt\(|\()", r"\1*\2", s)
    s = s.replace("^", "**")
    try:
        expr = sp.sympify(s, locals={"pi": sp.pi, "sqrt": sp.sqrt}, evaluate=True)
        if expr.free_symbols:
            # Allow simple symbolic comparison (e.g. 2x vs 2*x) only with single-letter symbols
            if any(len(str(sym)) > 1 for sym in expr.free_symbols):
                return None
        return expr
    except Exception:
        return None


def answers_equivalent(a: str, b: str, cache: dict[tuple[str, str], bool] | None = None) -> bool:
    """Return True iff two boxed answers are string-normalized equal or safely SymPy-equivalent."""
    na = norm_answer_str(a)
    nb = norm_answer_str(b)
    if na == nb:
        return True
    if not na or not nb:
        return False
    key = (na, nb) if na <= nb else (nb, na)
    if cache is not None and key in cache:
        return cache[key]

    equiv = False
    ea = _latex_to_sympy_expr(na)
    eb = _latex_to_sympy_expr(nb)
    if ea is not None and eb is not None:
        try:
            diff = ea - eb
            if diff == 0:
                equiv = True
            elif ea.free_symbols == eb.free_symbols:
                equiv = bool(sp.simplify(diff) == 0)
        except Exception:
            equiv = False

    if cache is not None:
        cache[key] = equiv
    return equiv


def compute_ranking_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute explicit lexicographic ranking columns (source priority strictly last).

    Sort order (best first):
      1. validity_tier DESC  (boxed=2, proof=1, unboxed_other=0)
      2. cleanliness_score DESC (no rubric artifact, no empty \\boxed{}, boxed near end, >=150 chars)
      3. length_tier DESC    ([400,2500]=2, [200,3500]=1, else=0)
      4. length_dist ASC     (|sol_len - 1200|, prefers moderate complete CoT)
      5. source_priority DESC (FINAL tie-breaker only)
    """
    out = df.copy()
    atype = out["answer_type"]
    out["_rank_validity"] = np.where(atype == "boxed", 2, np.where(atype == "proof", 1, 0)).astype(np.int8)

    sol = out["solution"]
    sol_len = sol.str.len().to_numpy()
    no_rubric = (~sol.str.contains(RE_RUBRIC_ARTIFACT)).to_numpy().astype(np.int8)
    no_empty_box = (~sol.str.contains(RE_EMPTY_BOXED_ANY)).to_numpy().astype(np.int8)
    boxed_pos = out["_boxed_pos"].to_numpy()
    near_end = np.where((atype == "boxed").to_numpy() & ((sol_len - boxed_pos) <= 250), 1, 0).astype(np.int8)
    has_steps = (sol_len >= 150).astype(np.int8)
    out["_rank_clean"] = (no_rubric * 2 + no_empty_box + near_end + has_steps).astype(np.int8)

    out["_rank_len_tier"] = np.where(
        (sol_len >= 400) & (sol_len <= 2500),
        2,
        np.where((sol_len >= 200) & (sol_len <= 3500), 1, 0),
    ).astype(np.int8)
    out["_rank_len_dist"] = np.abs(sol_len - 1200).astype(np.int32)
    out["_rank_source"] = out["source"].map(lambda s: SOURCE_PRIORITY.get(s, 0)).astype(np.int8)
    return out


def sort_ranked(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(
        by=["_rank_validity", "_rank_clean", "_rank_len_tier", "_rank_len_dist", "_rank_source"],
        ascending=[False, False, False, True, False],
        kind="mergesort",
    )


def format_sft_prompt(problem: str) -> str:
    return f"### Problem:\n{problem}\n\n### Solution:\n"


def format_sft_response(solution: str, eos_token: str = EOS_TOKEN) -> str:
    return f"{solution}{eos_token}"


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def deduplicate_and_quarantine(
    df_clean: pd.DataFrame,
    test_ws_set: set[str],
    test_safe_set: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Remove test leakage, deduplicate via norm_math_safe, and quarantine unresolved answer conflicts.

    NEVER majority-votes conflicting mathematical answers.
    """
    work = df_clean.copy()
    work["_p_ws"] = work["problem"].map(norm_ws)
    work["_p_safe"] = work["problem"].map(norm_math_safe)

    leak_mask = work["_p_ws"].isin(test_ws_set) | work["_p_safe"].isin(test_safe_set)
    leaked_rows = int(leak_mask.sum())
    work = work[~leak_mask].copy()

    # Exact duplicate (p_ws, solution) can be collapsed immediately without risk
    before_exact = len(work)
    work["_sol_norm"] = work["solution"].map(norm_ws)
    work = work.drop_duplicates(subset=["_p_ws", "_sol_norm"], keep="first")
    dropped_exact_ps = before_exact - len(work)

    # Identify unique vs duplicated norm_math_safe groups
    dup_mask = work.duplicated(subset=["_p_safe"], keep=False)
    df_unique = work[~dup_mask].copy()
    df_dups = work[dup_mask].copy()

    eq_cache: dict[tuple[str, str], bool] = {}
    kept_dup_indices: list[int] = []
    quarantine_rows: list[pd.DataFrame] = []

    stats = {
        "leaked_vs_test_removed": leaked_rows,
        "exact_problem_solution_dups_removed": dropped_exact_ps,
        "duplicate_groups_total": 0,
        "duplicate_rows_total": int(len(df_dups)),
        "agreed_string_groups": 0,
        "equiv_resolved_via_math": 0,
        "proof_or_unboxed_groups": 0,
        "quarantined_conflict_groups": 0,
        "quarantined_rows": 0,
        "duplicate_rows_collapsed": 0,
    }

    if not df_dups.empty:
        df_dups = compute_ranking_columns(df_dups)
        for group_id, (_key, grp) in enumerate(df_dups.groupby("_p_safe", sort=False)):
            stats["duplicate_groups_total"] += 1
            boxed_answers = [a for a in grp["final_answer"].tolist() if isinstance(a, str) and a.strip()]
            if not boxed_answers:
                stats["proof_or_unboxed_groups"] += 1
                best_idx = sort_ranked(grp).index[0]
                kept_dup_indices.append(best_idx)
                continue

            uniq_norm = list({norm_answer_str(a): a for a in boxed_answers}.values())
            if len(uniq_norm) == 1:
                stats["agreed_string_groups"] += 1
                best_idx = sort_ranked(grp).index[0]
                kept_dup_indices.append(best_idx)
                continue

            # Check pairwise mathematical equivalence against the first distinct boxed answer
            anchor = uniq_norm[0]
            all_equiv = all(answers_equivalent(anchor, other, cache=eq_cache) for other in uniq_norm[1:])
            if all_equiv:
                stats["equiv_resolved_via_math"] += 1
                best_idx = sort_ranked(grp).index[0]
                kept_dup_indices.append(best_idx)
            else:
                # UNRESOLVED CONFLICT — QUARANTINE ALL ROWS (NO majority voting!)
                stats["quarantined_conflict_groups"] += 1
                q = grp.copy()
                q["conflict_group_id"] = group_id
                q["conflicting_answers"] = json.dumps(uniq_norm, ensure_ascii=False)
                quarantine_rows.append(q)

    df_kept_dups = df_dups.loc[kept_dup_indices].copy() if kept_dup_indices else df_dups.iloc[0:0].copy()
    stats["duplicate_rows_collapsed"] = int(len(df_dups) - len(df_kept_dups) - sum(len(q) for q in quarantine_rows))

    df_dedup = pd.concat([df_unique, df_kept_dups], ignore_index=True)
    if quarantine_rows:
        df_quarantine = pd.concat(quarantine_rows, ignore_index=True)
        stats["quarantined_rows"] = int(len(df_quarantine))
    else:
        df_quarantine = df_clean.iloc[0:0].copy()
        df_quarantine["conflict_group_id"] = pd.Series(dtype="int64")
        df_quarantine["conflicting_answers"] = pd.Series(dtype="str")

    return df_dedup, df_quarantine, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--val-pilot-size", type=int, default=500)
    parser.add_argument("--subset-size", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for d in (CLEANED_DIR, DEDUPED_DIR, QUARANTINE_DIR, SFT_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    train_files = sorted(RAW_DIR.glob("train-*.parquet"))
    test_files = sorted(RAW_DIR.glob("test-*.parquet"))

    print("Loading raw parquet files (read-only)...")
    df_train = pq.read_table(train_files, columns=["source", "problem", "solution"]).to_pandas()
    df_test = pq.read_table(test_files, columns=["source", "problem", "solution"]).to_pandas()
    raw_train_count = len(df_train)
    raw_test_count = len(df_test)
    print(f"Loaded raw train={raw_train_count:,}, test={raw_test_count:,}")

    # =========================================================================
    # STEP 3: CLEAN, NORMALIZE & CLASSIFY (NO MANDATORY \boxed{} FILTER)
    # =========================================================================
    print("\n=== STEP 3: CLEANING, NORMALIZING & CLASSIFYING ANSWER TYPES ===")
    df_train["source"] = df_train["source"].fillna("unknown").astype(str).str.strip()
    df_train["problem"] = df_train["problem"].map(normalize_text).map(lambda s: RE_PROMPT_PREFIX.sub("", s).strip())
    df_train["solution"] = df_train["solution"].map(normalize_text)

    df_test["source"] = df_test["source"].fillna("unknown").astype(str).str.strip()
    df_test["problem"] = df_test["problem"].map(normalize_text).map(lambda s: RE_PROMPT_PREFIX.sub("", s).strip())
    df_test["solution"] = df_test["solution"].map(normalize_text)

    prob = df_train["problem"]
    sol = df_train["solution"]
    p_len = prob.str.len()
    s_len = sol.str.len()

    drop_counts = {}
    keep = pd.Series(True, index=df_train.index)

    def apply_filter(name: str, bad_mask: pd.Series):
        nonlocal keep
        newly_dropped = int((keep & bad_mask).sum())
        drop_counts[name] = newly_dropped
        keep &= ~bad_mask
        print(f"  Filter [{name:24s}]: dropped {newly_dropped:7,d} | remaining {int(keep.sum()):7,d}")

    apply_filter("empty_problem_or_sol", (p_len == 0) | (s_len == 0))
    apply_filter("utf8_replacement_char", prob.str.contains("\ufffd", regex=False) | sol.str.contains("\ufffd", regex=False))
    apply_filter("short_problem_lt15", p_len < 15)
    apply_filter("short_solution_lt50", s_len < 50)
    apply_filter("long_problem_gt4000", p_len > 4000)
    apply_filter("long_solution_gt8000", s_len > 8000)
    apply_filter("cjk_characters", prob.str.contains(RE_CJK) | sol.str.contains(RE_CJK))
    apply_filter("media_asy_or_url", prob.str.contains(RE_MEDIA) | sol.str.contains(RE_MEDIA))
    apply_filter("diagram_reference", prob.str.contains(RE_DIAGRAM_REF))

    df_clean = df_train[keep].copy().reset_index(drop=True)

    # Classify every surviving example without discarding proofs or valid unboxed answers
    classified = [classify_and_extract(p, s) for p, s in zip(df_clean["problem"], df_clean["solution"])]
    df_clean["answer_type"] = [c[0] for c in classified]
    df_clean["final_answer"] = [c[1] for c in classified]
    df_clean["_boxed_pos"] = [c[2] for c in classified]
    df_clean["solution"] = [c[3] for c in classified]
    df_clean["prob_chars"] = df_clean["problem"].str.len()
    df_clean["sol_chars"] = df_clean["solution"].str.len()

    # Check if stripping trailing empty \boxed{} ever left a solution too short (<50 chars)
    too_short_after_strip = df_clean["sol_chars"] < 50
    dropped_post_strip = int(too_short_after_strip.sum())
    drop_counts["short_after_empty_box_strip"] = dropped_post_strip
    if dropped_post_strip:
        df_clean = df_clean[~too_short_after_strip].reset_index(drop=True)
    print(f"  Filter [{'short_after_empty_box_strip':24s}]: dropped {dropped_post_strip:7,d} | remaining {len(df_clean):7,d}")

    cleaned_count = len(df_clean)
    cleaned_answer_types = {k: int(v) for k, v in df_clean["answer_type"].value_counts().items()}
    print("  Answer types (cleaned):", cleaned_answer_types)

    cleaned_cols = ["source", "problem", "solution", "answer_type", "final_answer", "prob_chars", "sol_chars"]
    cleaned_path = CLEANED_DIR / "numinamath_cot_cleaned.parquet"
    df_clean[cleaned_cols].to_parquet(cleaned_path, index=False, compression="zstd")
    print(f"Saved cleaned dataset ({cleaned_count:,} rows) to {cleaned_path}")

    # Classify test rows without dropping any row
    te_classified = [classify_and_extract(p, s) for p, s in zip(df_test["problem"], df_test["solution"])]
    df_test["answer_type"] = [c[0] for c in te_classified]
    df_test["final_answer"] = [c[1] for c in te_classified]

    # =========================================================================
    # STEP 4: DEDUPLICATE (MATH-SAFE) & QUARANTINE UNRESOLVED CONFLICTS
    # =========================================================================
    print("\n=== STEP 4: MATH-SAFE DEDUPLICATION & CONFLICT QUARANTINE ===")
    test_ws_set = set(df_test["problem"].map(norm_ws))
    test_safe_set = set(df_test["problem"].map(norm_math_safe))

    df_dedup, df_quarantine, dedup_stats = deduplicate_and_quarantine(df_clean, test_ws_set, test_safe_set)
    for k, v in dedup_stats.items():
        print(f"  {k:38s}: {v:,}")

    deduped_count = len(df_dedup)
    dedup_path = DEDUPED_DIR / "numinamath_cot_deduped.parquet"
    df_dedup[cleaned_cols].to_parquet(dedup_path, index=False, compression="zstd")
    print(f"Saved deduped dataset ({deduped_count:,} rows) to {dedup_path}")

    quarantine_cols = cleaned_cols + ["conflict_group_id", "conflicting_answers"]
    quarantine_path = QUARANTINE_DIR / "conflicting_duplicates.parquet"
    df_quarantine[quarantine_cols].to_parquet(quarantine_path, index=False, compression="zstd")
    print(f"Saved quarantined conflicts ({len(df_quarantine):,} rows) to {quarantine_path}")

    # =========================================================================
    # STEP 5: CREATE SFT TRAINING FORMAT FOR QWEN2.5-1.5B BASE
    # =========================================================================
    print("\n=== STEP 5: FORMATTING FOR QWEN2.5-1.5B BASE SFT ===")

    def add_sft_fields(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["prompt"] = out["problem"].map(format_sft_prompt)
        out["response"] = out["solution"].map(lambda s: format_sft_response(s, EOS_TOKEN))
        out["text"] = out["prompt"] + out["response"]
        return out

    df_sft_pool = add_sft_fields(df_dedup)
    df_sft_test = add_sft_fields(df_test)

    # =========================================================================
    # STEP 6: STRATIFIED SPLITS (TRAIN / TRAIN_50K SUBSET / VAL / VAL_500 / TEST)
    # =========================================================================
    print("\n=== STEP 6: PREPARING SPLITS & LEAKAGE CHECKS ===")
    rng = np.random.default_rng(args.seed)

    def stratified_sample_indices(df: pd.DataFrame, target_size: int, key_col: str = "source") -> list[int]:
        counts = df[key_col].value_counts()
        total = len(df)
        alloc = {k: max(1, int(round(target_size * c / total))) for k, c in counts.items()}
        alloc[counts.index[0]] += target_size - sum(alloc.values())
        chosen_all: list[int] = []
        for k, n_pick in alloc.items():
            idx = df.index[df[key_col] == k].to_numpy()
            chosen = rng.choice(idx, size=min(n_pick, len(idx)), replace=False)
            chosen_all.extend(chosen.tolist())
        return chosen_all

    val_indices = stratified_sample_indices(df_sft_pool, args.val_size, "source")
    val_mask = np.zeros(len(df_sft_pool), dtype=bool)
    val_mask[val_indices] = True

    df_val = df_sft_pool[val_mask].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    df_train_sft = df_sft_pool[~val_mask].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    # val_500: strict stratified subset of val for fast pilot eval
    val_500_idx = stratified_sample_indices(df_val, args.val_pilot_size, "source")
    df_val_500 = df_val.loc[val_500_idx].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    # train_50k: strict stratified subset of train for pilot runs (NOT an independent split!)
    sub_idx = stratified_sample_indices(df_train_sft, args.subset_size, "source")
    df_train_sub = df_train_sft.loc[sub_idx].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    # Cross-split leakage checks (norm_ws AND norm_math_safe)
    def key_sets(df: pd.DataFrame) -> tuple[set[str], set[str]]:
        return set(df["problem"].map(norm_ws)), set(df["problem"].map(norm_math_safe))

    tr_ws, tr_safe = key_sets(df_train_sft)
    t50_ws, t50_safe = key_sets(df_train_sub)
    va_ws, va_safe = key_sets(df_val)
    v500_ws, v500_safe = key_sets(df_val_500)
    te_ws, te_safe = key_sets(df_sft_test)

    leak_checks = {
        "train_val_ws": len(tr_ws & va_ws),
        "train_val_math_safe": len(tr_safe & va_safe),
        "train_test_ws": len(tr_ws & te_ws),
        "train_test_math_safe": len(tr_safe & te_safe),
        "val_test_ws": len(va_ws & te_ws),
        "val_test_math_safe": len(va_safe & te_safe),
        "train_50k_val_ws": len(t50_ws & va_ws),
        "train_50k_val_math_safe": len(t50_safe & va_safe),
        "train_50k_test_ws": len(t50_ws & te_ws),
        "train_50k_test_math_safe": len(t50_safe & te_safe),
        "train_50k_outside_train": len(t50_safe - tr_safe),
        "val_500_outside_val": len(v500_safe - va_safe),
        "train_internal_dup_math_safe": int(df_train_sft["problem"].map(norm_math_safe).duplicated().sum()),
        "val_internal_dup_math_safe": int(df_val["problem"].map(norm_math_safe).duplicated().sum()),
    }
    print("  Leakage & subset checks:", leak_checks)
    assert all(v == 0 for v in leak_checks.values()), f"Leakage/subset check failed: {leak_checks}"

    sft_cols = ["source", "answer_type", "problem", "solution", "final_answer", "prompt", "response", "text"]

    split_paths = {
        "train": SFT_DIR / "train.parquet",
        "train_50k": SFT_DIR / "train_50k.parquet",
        "val": SFT_DIR / "val.parquet",
        "val_500": SFT_DIR / "val_500.parquet",
        "test": SFT_DIR / "test.parquet",
    }
    df_train_sft[sft_cols].to_parquet(split_paths["train"], index=False, compression="zstd")
    df_train_sub[sft_cols].to_parquet(split_paths["train_50k"], index=False, compression="zstd")
    df_val[sft_cols].to_parquet(split_paths["val"], index=False, compression="zstd")
    df_val_500[sft_cols].to_parquet(split_paths["val_500"], index=False, compression="zstd")
    df_sft_test[sft_cols].to_parquet(split_paths["test"], index=False, compression="zstd")

    df_val[sft_cols].to_json(SFT_DIR / "val.jsonl", orient="records", lines=True, force_ascii=False)
    df_val_500[sft_cols].to_json(SFT_DIR / "val_500.jsonl", orient="records", lines=True, force_ascii=False)
    df_sft_test[sft_cols].to_json(SFT_DIR / "test.jsonl", orient="records", lines=True, force_ascii=False)

    def split_meta(df: pd.DataFrame, path: Path, **extra) -> dict:
        meta = {
            "count": int(len(df)),
            "path": str(path),
            "sha256": file_sha256(path),
            "sources": {k: int(v) for k, v in df["source"].value_counts().items()},
            "answer_types": {k: int(v) for k, v in df["answer_type"].value_counts().items()},
        }
        meta.update(extra)
        return meta

    summary = {
        "pipeline_version": "v2_remediated",
        "raw_train_count": raw_train_count,
        "raw_test_count": raw_test_count,
        "step3_filter_drops": drop_counts,
        "step3_cleaned_count": cleaned_count,
        "step3_retention_pct": round(100.0 * cleaned_count / raw_train_count, 2),
        "step3_answer_types": cleaned_answer_types,
        "step4_dedup_and_quarantine": dedup_stats,
        "step4_deduped_count": deduped_count,
        "step4_quarantined_path": str(quarantine_path),
        "step4_retention_pct_of_raw": round(100.0 * deduped_count / raw_train_count, 2),
        "ranking_order": [
            "validity_tier DESC (boxed=2, proof=1, unboxed_other=0)",
            "cleanliness_score DESC (no rubric artifact, no empty boxed, boxed near end, >=150 chars)",
            "length_tier DESC ([400,2500]=2, [200,3500]=1, else=0)",
            "abs(sol_len - 1200) ASC",
            "source_priority DESC (FINAL tie-breaker only)",
        ],
        "step5_template": {
            "prompt": "### Problem:\n{problem}\n\n### Solution:\n",
            "response": "{solution}<|endoftext|>",
            "eos_token": EOS_TOKEN,
            "note": "Completion-friendly base-model format; preserves boxed, proof, and unboxed_other examples.",
        },
        "step6_splits": {
            "train": split_meta(df_train_sft, split_paths["train"], independent_split=True),
            "train_50k": split_meta(
                df_train_sub,
                split_paths["train_50k"],
                independent_split=False,
                subset_of="train",
                overlap_with_train=int(len(t50_safe & tr_safe)),
                warning="Strict stratified subset of train.parquet; never evaluate on train.parquet after training on train_50k.",
            ),
            "val": split_meta(df_val, split_paths["val"], independent_split=True),
            "val_500": split_meta(
                df_val_500,
                split_paths["val_500"],
                independent_split=False,
                subset_of="val",
                overlap_with_val=int(len(v500_safe & va_safe)),
            ),
            "test": split_meta(df_sft_test, split_paths["test"], independent_split=True),
        },
        "cross_split_leakage_checks": leak_checks,
        "seed": args.seed,
    }

    report_path = REPORT_DIR / "02_pipeline_summary.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved summary report to {report_path}")
    print(
        f"FINAL COUNTS: train={len(df_train_sft):,}, train_50k={len(df_train_sub):,} (subset of train), "
        f"val={len(df_val):,}, val_500={len(df_val_500):,} (subset of val), "
        f"test={len(df_sft_test):,}, quarantined={len(df_quarantine):,}"
    )


if __name__ == "__main__":
    main()
