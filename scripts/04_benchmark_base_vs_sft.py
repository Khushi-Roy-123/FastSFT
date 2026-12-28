#!/usr/bin/env python3
"""
Side-by-side benchmark comparing base Qwen2.5-1.5B vs a finetuned Unsloth LoRA adapter.

Features:
  - Identical 4-bit NF4 base weights, greedy decoding, prompt template, and left-padded batching.
  - Length-sorted batching for faster generation, restored to original order for paired analysis.
  - Incremental JSONL flush per batch (safe against laptop sleep/interruption).
  - Dual grading:
      * strict: exact pipeline pipe.answers_equivalent()
      * normalized: unwraps \\text/\\mathrm/\\textbf, escaped symbols (\\$, \\%), thousands commas,
        simple variable prefixes (x = ...), single-letter MCQ labels, numeric percentages (15% == 0.15),
        element-wise tuples, and safe SymPy equivalence (e/exp, 2x, i, sqrt, pi).
  - Reports 95% Wilson CIs, exact two-sided McNemar p-value, paired diff 95% CI, per-source breakdown,
    boxed rate, EOS stop rate, and mean/median/p95 generation length.

Usage:
  python scripts/04_benchmark_base_vs_sft.py \
      --adapter outputs/runs/pilot_8gb_1k_v2/final_adapter \
      --eval-file data/sft/val.jsonl \
      --batch-size 16 \
      --max-new-tokens 1024 \
      --include-non-boxed \
      --run-name audit_pilot1k_val2000
"""

import argparse
import importlib.util
import json
import math
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BASE = PROJECT_DIR / "models" / "Qwen2.5-1.5B"
DEFAULT_EVAL = PROJECT_DIR / "data" / "sft" / "val.jsonl"
DEFAULT_OUT_ROOT = PROJECT_DIR / "outputs" / "benchmarks"

RE_TEXT_WRAP = re.compile(r"\\(?:text|mathrm|textbf|mathbf|mathit|mbox|operatorname)\{([^{}]*)\}")
RE_VAR_PREFIX = re.compile(r"^[a-z]\s*=\s*(?!.*=)")
RE_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
RE_SIMPLE_FRAC = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
RE_SIMPLE_SQRT = re.compile(r"\\sqrt\{([^{}]+)\}")
RE_SAFE_NUM = re.compile(r"^-?\d+(?:\.\d+)?$")
RE_SAFE_SIMPLE_FRAC = re.compile(r"^-?\d+\s*/\s*-?\d+$")
RE_SAFE_SYMPY_CHARS = re.compile(r"^[0-9a-zA-Z+\-*/^().\s]+$")
RE_MCQ_SINGLE = re.compile(r"^\(?([a-e])\)?$")
RE_MCQ_PREFIX = re.compile(r"^\(?([a-e])\)?(?:\s|[:.)\\]|$)")
RE_TRAILING_DEG = re.compile(r"\^\s*\{?\s*\\circ\s*\}?")


def _load_pipeline_helpers():
    spec = importlib.util.spec_from_file_location(
        "pipe_mod", PROJECT_DIR / "scripts" / "02_clean_dedup_format_split.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pipe_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def normalize_answer_for_eval(ans: str) -> str:
    """Normalize LaTeX/text formatting for evaluation grading without altering math semantics."""
    import unicodedata

    if not isinstance(ans, str):
        return ""
    s = unicodedata.normalize("NFC", ans).strip()
    # Unwrap nested text/font commands
    for _ in range(4):
        s_new = RE_TEXT_WRAP.sub(r"\1", s)
        if s_new == s:
            break
        s = s_new
    s = s.lower()
    # Strip math delimiters and spacing commands
    for tok in (r"\left", r"\right", r"\displaystyle", r"\$", "$", r"\(", r"\)", r"\[", r"\]"):
        s = s.replace(tok, "")
    s = s.replace(r"\%", "%")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace(r"\geqslant", r"\ge").replace(r"\geq", r"\ge")
    s = s.replace(r"\leqslant", r"\le").replace(r"\leq", r"\le")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*")
    s = s.replace(r"\quad", "").replace(r"\qquad", "")
    s = s.replace(r"\,", "").replace(r"\;", "").replace(r"\:", "").replace(r"\ ", "").replace(r"\!", "").replace("~", "")
    s = RE_TRAILING_DEG.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.rstrip(".;:")
    # Remove thousands separator inside numbers (e.g., 1,397.50 -> 1397.50) without breaking tuples (3, 6)
    s = RE_THOUSANDS_COMMA.sub("", s)
    # Remove spaces for canonical comparison
    s = s.replace(" ", "")
    # Strip single leading variable assignment (e.g., x=33 -> 33)
    s = RE_VAR_PREFIX.sub("", s)
    return s


def _parse_numeric_fraction(s: str) -> Fraction | None:
    if RE_SAFE_NUM.match(s):
        try:
            return Fraction(s)
        except Exception:
            return None
    if RE_SAFE_SIMPLE_FRAC.match(s):
        num_s, den_s = s.split("/", 1)
        try:
            den = int(den_s)
            if den != 0:
                return Fraction(int(num_s), den)
        except Exception:
            return None
    return None


def _parse_eval_sympy(raw: str):
    import sympy as sp

    s = normalize_answer_for_eval(raw)
    if not s or len(s) > 80 or "%" in s:
        return None
    frac = _parse_numeric_fraction(s)
    if frac is not None:
        return sp.Rational(frac.numerator, frac.denominator)
    s = s.replace(r"\pi", "pi")
    for _ in range(4):
        s_new = RE_SIMPLE_FRAC.sub(r"((\1)/(\2))", s)
        s_new = RE_SIMPLE_SQRT.sub(r"sqrt(\1)", s_new)
        if s_new == s:
            break
        s = s_new
    if "\\" in s or not RE_SAFE_SYMPY_CHARS.match(s):
        return None
    # Convert ln -> log
    s = re.sub(r"\bln\(", "log(", s)
    # Safe implicit multiplication (e.g. 2x, 2i, 2pi, 2e, 2sqrt(, )( )
    s = re.sub(r"(\d)(pi|sqrt\(|exp\(|log\(|sin\(|cos\(|tan\(|[a-z]\b)", r"\1*\2", s)
    s = re.sub(r"(\))(\d|pi|sqrt\(|\(|[a-z]\b)", r"\1*\2", s)
    s = s.replace("^", "**")
    local_map = {
        "pi": sp.pi,
        "e": sp.E,
        "i": sp.I,
        "sqrt": sp.sqrt,
        "exp": sp.exp,
        "log": sp.log,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
    }
    try:
        expr = sp.sympify(s, locals=local_map, evaluate=True)
        if getattr(expr, "free_symbols", None) and any(len(str(sym)) > 1 for sym in expr.free_symbols):
            return None
        return expr
    except Exception:
        return None


def _split_top_level_tuple(s: str) -> list[str] | None:
    if len(s) < 5 or s[0] not in "([" or s[-1] not in ")]":
        return None
    if (s[0] == "(" and s[-1] != ")") or (s[0] == "[" and s[-1] != "]"):
        return None
    inner = s[1:-1]
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(inner):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(inner[start:i])
            start = i + 1
    parts.append(inner[start:])
    return parts if len(parts) >= 2 else None


def answers_equivalent_normalized(
    pred: str | None,
    gold: str | None,
    pipe: Any,
    cache: dict[tuple[str, str], bool] | None = None,
) -> bool:
    """Normalized math grader handling text wrappers, escaped symbols, %, var=, MCQ, tuples, and SymPy."""
    if not pred or not gold:
        return False
    if pipe.answers_equivalent(pred, gold):
        return True

    na = normalize_answer_for_eval(pred)
    nb = normalize_answer_for_eval(gold)
    if not na or not nb:
        return False
    if na == nb:
        return True

    key = (na, nb) if na <= nb else (nb, na)
    if cache is not None and key in cache:
        return cache[key]

    def _finish(val: bool) -> bool:
        if cache is not None:
            cache[key] = val
        return val

    # MCQ single-letter equivalence (e.g., "(c) x+1" vs "c", never "(c)" vs "(d)")
    ma, mb = RE_MCQ_SINGLE.match(na), RE_MCQ_SINGLE.match(nb)
    if ma and not mb:
        mp = RE_MCQ_PREFIX.match(nb)
        if mp and mp.group(1) == ma.group(1) and len(nb) > 2:
            # Guard against plain variable expressions like "a+b" or "b^2"
            if nb[1:2] in (":", ")", ".") or nb.startswith(f"({ma.group(1)})"):
                return _finish(True)
    if mb and not ma:
        mp = RE_MCQ_PREFIX.match(na)
        if mp and mp.group(1) == mb.group(1) and len(na) > 2:
            if na[1:2] in (":", ")", ".") or na.startswith(f"({mb.group(1)})"):
                return _finish(True)

    # Percentage equivalence (15% == 0.15 == \frac{3}{20}, NOT 15% == 15)
    a_pct, b_pct = na.endswith("%"), nb.endswith("%")
    if a_pct != b_pct:
        import sympy as sp

        pct_s = na[:-1] if a_pct else nb[:-1]
        other_s = nb if a_pct else na
        e_pct = _parse_eval_sympy(pct_s)
        e_other = _parse_eval_sympy(other_s)
        if e_pct is not None and e_other is not None:
            try:
                return _finish(bool(sp.simplify(e_pct / 100 - e_other) == 0))
            except Exception:
                pass

    # Element-wise tuple / interval comparison
    ta, tb = _split_top_level_tuple(na), _split_top_level_tuple(nb)
    if ta is not None and tb is not None and len(ta) == len(tb) and na[0] == nb[0] and na[-1] == nb[-1]:
        return _finish(all(answers_equivalent_normalized(x, y, pipe, cache=cache) for x, y in zip(ta, tb)))

    # Safe SymPy equivalence
    import sympy as sp

    ea, eb = _parse_eval_sympy(na), _parse_eval_sympy(nb)
    if ea is not None and eb is not None:
        try:
            diff = ea - eb
            if diff == 0:
                return _finish(True)
            if ea.free_symbols == eb.free_symbols:
                return _finish(bool(sp.simplify(diff) == 0))
        except Exception:
            pass
    return _finish(False)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval returned as (low_pct, high_pct)."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def mcnemar_exact_p(sft_only: int, base_only: int) -> float:
    n_disc = sft_only + base_only
    if n_disc == 0:
        return 1.0
    m = min(sft_only, base_only)
    tail = sum(math.comb(n_disc, k) for k in range(0, m + 1)) / (2 ** n_disc)
    return min(1.0, 2.0 * tail)


def paired_diff_ci(sft_only: int, base_only: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wald confidence interval for paired accuracy difference (p_sft - p_base) in percentage points."""
    if n <= 0:
        return (0.0, 0.0)
    diff = (sft_only - base_only) / n
    var = max(0.0, ((sft_only + base_only) / n - diff * diff) / n)
    half = z * math.sqrt(var)
    return (round(100.0 * (diff - half), 2), round(100.0 * (diff + half), 2))


def load_eval_rows(path: Path, max_samples: int | None = None, boxed_only: bool = True) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if path.suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    elif path.suffix == ".parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(path).to_pylist()
    else:
        raise ValueError(f"Unsupported eval file format: {path}")

    if boxed_only:
        rows = [r for r in rows if r.get("answer_type") == "boxed" and r.get("final_answer")]
    if max_samples is not None and max_samples > 0:
        rows = rows[:max_samples]
    if not rows:
        raise ValueError(f"No evaluation rows loaded from {path}")
    for i, r in enumerate(rows):
        r["_orig_idx"] = i
    return rows


def summarize_predictions(preds: list[dict[str, Any]], label: str, elapsed: float, total_gen_tokens: int) -> dict[str, Any]:
    n_all = len(preds)
    boxed_eval = [p for p in preds if p["answer_type"] == "boxed" and p["gold_answer"]]
    n_b = len(boxed_eval)
    strict_ok = sum(p["correct_strict"] for p in boxed_eval)
    norm_ok = sum(p["correct_norm"] for p in boxed_eval)
    lens = sorted(p["gen_tokens"] for p in preds)
    return {
        "label": label,
        "num_examples_total": n_all,
        "num_examples_boxed_eval": n_b,
        "strict_correct": int(strict_ok),
        "strict_accuracy_pct": round(100.0 * strict_ok / n_b, 2) if n_b else 0.0,
        "strict_ci95_pct": list(wilson_ci(strict_ok, n_b)),
        "norm_correct": int(norm_ok),
        "norm_accuracy_pct": round(100.0 * norm_ok / n_b, 2) if n_b else 0.0,
        "norm_ci95_pct": list(wilson_ci(norm_ok, n_b)),
        "boxed_rate_all_pct": round(100.0 * sum(p["has_boxed"] for p in preds) / n_all, 2),
        "boxed_rate_on_boxed_pct": round(100.0 * sum(p["has_boxed"] for p in boxed_eval) / n_b, 2) if n_b else 0.0,
        "eos_stop_rate_pct": round(100.0 * sum(p["stopped_eos"] for p in preds) / n_all, 2),
        "hit_max_tokens_count": int(sum(not p["stopped_eos"] for p in preds)),
        "mean_gen_tokens": round(sum(lens) / n_all, 1),
        "median_gen_tokens": int(lens[n_all // 2]),
        "p95_gen_tokens": int(lens[min(n_all - 1, int(0.95 * n_all))]),
        "elapsed_sec": round(elapsed, 2),
        "tokens_per_sec": round(total_gen_tokens / max(elapsed, 1e-6), 1),
    }


def evaluate_model(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    pipe: Any,
    batch_size: int,
    max_new_tokens: int,
    label: str,
    partial_jsonl: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    eos_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = eos_id

    # Sort by prompt length for minimal left-padding waste (identical greedy decoding!)
    sorted_rows = sorted(rows, key=lambda r: len(r["prompt"]))
    strict_cache: dict[tuple[str, str], bool] = {}
    norm_cache: dict[tuple[str, str], bool] = {}

    preds: list[dict[str, Any]] = []
    total_gen_tokens = 0
    t0 = time.perf_counter()

    with open(partial_jsonl, "w", encoding="utf-8") as fout:
        for start in range(0, len(sorted_rows), batch_size):
            batch = sorted_rows[start : start + batch_size]
            prompts = [r["prompt"] for r in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            input_width = enc["input_ids"].shape[1]

            with torch.inference_mode():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_id,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )

            gen_batch = out_ids[:, input_width:].cpu()
            del out_ids, enc

            for row, gen_ids in zip(batch, gen_batch):
                ids_list = gen_ids.tolist()
                stopped_eos = eos_id in ids_list
                if stopped_eos:
                    ids_trimmed = ids_list[: ids_list.index(eos_id)]
                else:
                    ids_trimmed = ids_list
                if tokenizer.pad_token_id != eos_id:
                    while ids_trimmed and ids_trimmed[-1] == tokenizer.pad_token_id:
                        ids_trimmed.pop()

                total_gen_tokens += len(ids_trimmed)
                text = tokenizer.decode(ids_trimmed, skip_special_tokens=True)
                pred_ans, _ = pipe.extract_last_valid_boxed(text)
                gold_ans = row.get("final_answer")
                atype = row.get("answer_type", "boxed")
                has_boxed = pred_ans is not None
                is_strict = bool(
                    atype == "boxed" and has_boxed and gold_ans and pipe.answers_equivalent(pred_ans, gold_ans, cache=strict_cache)
                )
                is_norm = bool(
                    atype == "boxed" and has_boxed and gold_ans and answers_equivalent_normalized(pred_ans, gold_ans, pipe, cache=norm_cache)
                )
                rec = {
                    "index": row["_orig_idx"],
                    "source": row.get("source"),
                    "answer_type": atype,
                    "gold_answer": gold_ans,
                    "pred_answer": pred_ans,
                    "has_boxed": has_boxed,
                    "stopped_eos": stopped_eos,
                    "gen_tokens": len(ids_trimmed),
                    "correct_strict": is_strict,
                    "correct_norm": is_norm,
                    "response": text,
                }
                preds.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            done = min(start + batch_size, len(sorted_rows))
            if done % (batch_size * 4) == 0 or done == len(sorted_rows):
                elapsed = time.perf_counter() - t0
                tps = total_gen_tokens / max(elapsed, 1e-6)
                eta = (elapsed / done) * (len(sorted_rows) - done)
                print(f"  [{label}] {done:4d}/{len(sorted_rows)} ({elapsed:6.1f}s elapsed, {tps:5.1f} tok/s, ETA {eta/60:4.1f}m)", flush=True)

    elapsed = time.perf_counter() - t0
    preds.sort(key=lambda r: r["index"])
    summary = summarize_predictions(preds, label, elapsed, total_gen_tokens)
    return preds, summary


def build_comparison(
    base_preds: list[dict[str, Any]],
    sft_preds: list[dict[str, Any]],
    base_summary: dict[str, Any],
    sft_summary: dict[str, Any],
    args: Any,
) -> tuple[dict[str, Any], str]:
    paired_boxed = [(b, s) for b, s in zip(base_preds, sft_preds) if b["answer_type"] == "boxed" and b["gold_answer"]]
    nb = len(paired_boxed)

    def pair_stats(key: str) -> dict[str, Any]:
        sft_only = sum((not b[key]) and s[key] for b, s in paired_boxed)
        base_only = sum(b[key] and (not s[key]) for b, s in paired_boxed)
        both_ok = sum(b[key] and s[key] for b, s in paired_boxed)
        both_bad = sum((not b[key]) and (not s[key]) for b, s in paired_boxed)
        return {
            "sft_only_correct": sft_only,
            "base_only_correct": base_only,
            "both_correct": both_ok,
            "both_wrong": both_bad,
            "delta_pct": round(100.0 * (sft_only - base_only) / nb, 2) if nb else 0.0,
            "delta_ci95_pct": list(paired_diff_ci(sft_only, base_only, nb)),
            "mcnemar_p_two_sided": mcnemar_exact_p(sft_only, base_only),
        }

    strict_pair = pair_stats("correct_strict")
    norm_pair = pair_stats("correct_norm")

    by_src: dict[str, dict[str, Any]] = {}
    groups = defaultdict(list)
    for b, s in paired_boxed:
        groups[b["source"]].append((b, s))
    for src, pairs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        ns = len(pairs)
        bs = sum(b["correct_strict"] for b, _ in pairs)
        ss = sum(s["correct_strict"] for _, s in pairs)
        bn = sum(b["correct_norm"] for b, _ in pairs)
        sn = sum(s["correct_norm"] for _, s in pairs)
        by_src[src] = {
            "n_boxed": ns,
            "base_strict": bs,
            "sft_strict": ss,
            "base_strict_pct": round(100.0 * bs / ns, 1),
            "sft_strict_pct": round(100.0 * ss / ns, 1),
            "base_norm": bn,
            "sft_norm": sn,
            "base_norm_pct": round(100.0 * bn / ns, 1),
            "sft_norm_pct": round(100.0 * sn / ns, 1),
            "delta_norm_pct": round(100.0 * (sn - bn) / ns, 1),
            "base_eos_pct": round(100.0 * sum(b["stopped_eos"] for b, _ in pairs) / ns, 1),
            "sft_eos_pct": round(100.0 * sum(s["stopped_eos"] for _, s in pairs) / ns, 1),
        }

    comp = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": str(args.base_model),
        "adapter": str(args.adapter),
        "eval_file": str(args.eval_file),
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "base": base_summary,
        "sft": sft_summary,
        "pairwise_strict": strict_pair,
        "pairwise_normalized": norm_pair,
        "per_source_boxed": by_src,
    }

    md = [
        "# Base vs Finetuned Validation Audit",
        "",
        f"- **Eval file**: `{args.eval_file}` (`{len(base_preds)}` total, `{nb}` boxed scored)",
        f"- **Base model**: `{args.base_model}` (4-bit NF4, greedy)",
        f"- **Adapter**: `{args.adapter}`",
        f"- **Decoding**: `do_sample=False`, `max_new_tokens={args.max_new_tokens}`, `batch_size={args.batch_size}`",
        "",
        "## Overall Metrics",
        "",
        "| Metric | Base (95% CI) | Finetuned (95% CI) | Delta (95% CI) |",
        "|---|---:|---:|---:|",
        f"| Strict Accuracy (%) | {base_summary['strict_accuracy_pct']} [{base_summary['strict_ci95_pct'][0]}, {base_summary['strict_ci95_pct'][1]}] ({base_summary['strict_correct']}/{nb}) | {sft_summary['strict_accuracy_pct']} [{sft_summary['strict_ci95_pct'][0]}, {sft_summary['strict_ci95_pct'][1]}] ({sft_summary['strict_correct']}/{nb}) | {strict_pair['delta_pct']:+.2f} [{strict_pair['delta_ci95_pct'][0]:+.2f}, {strict_pair['delta_ci95_pct'][1]:+.2f}] |",
        f"| Normalized Accuracy (%) | {base_summary['norm_accuracy_pct']} [{base_summary['norm_ci95_pct'][0]}, {base_summary['norm_ci95_pct'][1]}] ({base_summary['norm_correct']}/{nb}) | {sft_summary['norm_accuracy_pct']} [{sft_summary['norm_ci95_pct'][0]}, {sft_summary['norm_ci95_pct'][1]}] ({sft_summary['norm_correct']}/{nb}) | {norm_pair['delta_pct']:+.2f} [{norm_pair['delta_ci95_pct'][0]:+.2f}, {norm_pair['delta_ci95_pct'][1]:+.2f}] |",
        f"| `\\boxed{{}}` Rate (all) | {base_summary['boxed_rate_all_pct']}% | {sft_summary['boxed_rate_all_pct']}% | {sft_summary['boxed_rate_all_pct'] - base_summary['boxed_rate_all_pct']:+.2f} pp |",
        f"| `\\boxed{{}}` Rate (boxed) | {base_summary['boxed_rate_on_boxed_pct']}% | {sft_summary['boxed_rate_on_boxed_pct']}% | {sft_summary['boxed_rate_on_boxed_pct'] - base_summary['boxed_rate_on_boxed_pct']:+.2f} pp |",
        f"| EOS Stop Rate | {base_summary['eos_stop_rate_pct']}% | {sft_summary['eos_stop_rate_pct']}% | {sft_summary['eos_stop_rate_pct'] - base_summary['eos_stop_rate_pct']:+.2f} pp |",
        f"| Mean / Median / P95 Tokens | {base_summary['mean_gen_tokens']} / {base_summary['median_gen_tokens']} / {base_summary['p95_gen_tokens']} | {sft_summary['mean_gen_tokens']} / {sft_summary['median_gen_tokens']} / {sft_summary['p95_gen_tokens']} | {sft_summary['mean_gen_tokens'] - base_summary['mean_gen_tokens']:+.1f} mean |",
        f"| Throughput (tok/s) | {base_summary['tokens_per_sec']} | {sft_summary['tokens_per_sec']} | — |",
        "",
        "## Paired McNemar Tests (Boxed)",
        f"- **Strict**: SFT-only={strict_pair['sft_only_correct']}, Base-only={strict_pair['base_only_correct']}, Both={strict_pair['both_correct']}, Neither={strict_pair['both_wrong']}, exact p=`{strict_pair['mcnemar_p_two_sided']:.3e}`",
        f"- **Normalized**: SFT-only={norm_pair['sft_only_correct']}, Base-only={norm_pair['base_only_correct']}, Both={norm_pair['both_correct']}, Neither={norm_pair['both_wrong']}, exact p=`{norm_pair['mcnemar_p_two_sided']:.3e}`",
        "",
        "## Per-Source Breakdown (Boxed)",
        "",
        "| Source | n | Base Strict | SFT Strict | Base Norm | SFT Norm | Δ Norm (pp) | Base EOS | SFT EOS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for src, st in by_src.items():
        md.append(
            f"| `{src}` | {st['n_boxed']} | {st['base_strict_pct']}% ({st['base_strict']}) | {st['sft_strict_pct']}% ({st['sft_strict']}) | "
            f"{st['base_norm_pct']}% ({st['base_norm']}) | {st['sft_norm_pct']}% ({st['sft_norm']}) | {st['delta_norm_pct']:+.1f} | "
            f"{st['base_eos_pct']}% | {st['sft_eos_pct']}% |"
        )
    return comp, "\n".join(md) + "\n"


def make_out_dir(out_root: Path, run_name: str | None) -> Path:
    if run_name:
        d = out_root / run_name
        if d.exists():
            raise FileExistsError(f"Benchmark directory already exists (refusing to overwrite): {d}")
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        d = out_root / f"bench_{ts}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--include-non-boxed", action="store_true", help="Generate on all rows; accuracy scored on boxed subset")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    args = parser.parse_args()

    if not args.adapter.is_dir() or not (args.adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Invalid LoRA adapter directory: {args.adapter}")

    out_dir = make_out_dir(args.out_root, args.run_name)
    pipe = _load_pipeline_helpers()
    rows = load_eval_rows(args.eval_file, max_samples=args.max_samples, boxed_only=not args.include_non_boxed)
    print(f"Benchmarking on {len(rows)} examples from {args.eval_file} (boxed_only={not args.include_non_boxed})")
    print(f"Base: {args.base_model} | Adapter: {args.adapter} | Output: {out_dir}")

    # Import Unsloth FIRST
    from unsloth import FastLanguageModel
    import torch
    from peft import PeftModel

    print("\n=== LOADING BASE MODEL (4-bit NF4) ===")
    base_model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(args.base_model),
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(base_model)

    print(f"\n=== EVALUATING BASE MODEL (batch={args.batch_size}, max_new={args.max_new_tokens}) ===")
    torch.cuda.reset_peak_memory_stats()
    base_preds, base_summary = evaluate_model(
        base_model, tokenizer, rows, pipe, args.batch_size, args.max_new_tokens, "base", out_dir / "base_predictions.partial.jsonl"
    )
    base_summary["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    write_jsonl(out_dir / "base_predictions.jsonl", base_preds)
    (out_dir / "base_predictions.partial.jsonl").unlink(missing_ok=True)
    print("Base summary:", json.dumps(base_summary, indent=2), flush=True)

    print("\n=== ATTACHING FINETUNED LORA ADAPTER ===")
    sft_model = PeftModel.from_pretrained(base_model, str(args.adapter))
    FastLanguageModel.for_inference(sft_model)

    print(f"\n=== EVALUATING FINETUNED MODEL (batch={args.batch_size}, max_new={args.max_new_tokens}) ===")
    torch.cuda.reset_peak_memory_stats()
    sft_preds, sft_summary = evaluate_model(
        sft_model, tokenizer, rows, pipe, args.batch_size, args.max_new_tokens, "sft", out_dir / "sft_predictions.partial.jsonl"
    )
    sft_summary["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    write_jsonl(out_dir / "sft_predictions.jsonl", sft_preds)
    (out_dir / "sft_predictions.partial.jsonl").unlink(missing_ok=True)
    print("SFT summary:", json.dumps(sft_summary, indent=2), flush=True)

    comp, md = build_comparison(base_preds, sft_preds, base_summary, sft_summary, args)
    (out_dir / "summary.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    (out_dir / "comparison.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
