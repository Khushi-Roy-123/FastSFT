"""Shared evaluation loop, summarization, and markdown comparison reporting."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mathllm.math_text import answers_equivalent, answers_equivalent_normalized, extract_last_valid_boxed
from mathllm.stats import mcnemar_exact_p, paired_diff_ci, wilson_ci


def load_eval_rows(path: Path, max_samples: int | None = None, boxed_only: bool = True) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    elif path.suffix == ".parquet":
        import pyarrow.parquet as pq
        rows = pq.read_table(path).to_pylist()
    else:
        raise ValueError(f"Unsupported eval file format: {path}")
    if boxed_only:
        rows = [r for r in rows if r.get("answer_type") == "boxed" and r.get("final_answer")]
    if max_samples:
        rows = rows[:max_samples]
    if not rows:
        raise ValueError(f"No evaluation rows loaded from {path}")
    for i, r in enumerate(rows):
        r["_orig_idx"] = i
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_out_dir(out_root: Path, run_name: str | None) -> Path:
    if run_name:
        d = out_root / run_name
        if d.exists():
            raise FileExistsError(f"Benchmark directory already exists: {d}")
    else:
        d = out_root / f"bench_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def summarize_predictions(preds: list[dict[str, Any]], label: str, elapsed: float, total_gen_tokens: int) -> dict[str, Any]:
    n_all = len(preds)
    boxed = [p for p in preds if p["answer_type"] == "boxed" and p["gold_answer"]]
    n_b = len(boxed)
    strict_ok = sum(p["correct_strict"] for p in boxed)
    norm_ok = sum(p["correct_norm"] for p in boxed)
    lens = sorted(p["gen_tokens"] for p in preds)
    return {
        "label": label, "num_examples_total": n_all, "num_examples_boxed_eval": n_b,
        "strict_correct": int(strict_ok), "strict_accuracy_pct": round(100.0 * strict_ok / n_b, 2) if n_b else 0.0,
        "strict_ci95_pct": list(wilson_ci(strict_ok, n_b)),
        "norm_correct": int(norm_ok), "norm_accuracy_pct": round(100.0 * norm_ok / n_b, 2) if n_b else 0.0,
        "norm_ci95_pct": list(wilson_ci(norm_ok, n_b)),
        "boxed_rate_all_pct": round(100.0 * sum(p["has_boxed"] for p in preds) / n_all, 2),
        "boxed_rate_on_boxed_pct": round(100.0 * sum(p["has_boxed"] for p in boxed) / n_b, 2) if n_b else 0.0,
        "eos_stop_rate_pct": round(100.0 * sum(p["stopped_eos"] for p in preds) / n_all, 2),
        "hit_max_tokens_count": int(sum(not p["stopped_eos"] for p in preds)),
        "mean_gen_tokens": round(sum(lens) / n_all, 1),
        "median_gen_tokens": int(lens[n_all // 2]),
        "p95_gen_tokens": int(lens[min(n_all - 1, int(0.95 * n_all))]),
        "elapsed_sec": round(elapsed, 2), "tokens_per_sec": round(total_gen_tokens / max(elapsed, 1e-6), 1),
    }


def evaluate_model(
    model: Any, tokenizer: Any, rows: list[dict[str, Any]], batch_size: int,
    max_new_tokens: int, label: str, partial_jsonl: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    eos_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    tokenizer.pad_token_id = eos_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id
    sorted_rows = sorted(rows, key=lambda r: len(r["prompt"]))
    strict_cache, norm_cache, preds, total_toks = {}, {}, [], 0
    t0 = time.perf_counter()

    with open(partial_jsonl, "w", encoding="utf-8") as fout:
        for start in range(0, len(sorted_rows), batch_size):
            batch = sorted_rows[start : start + batch_size]
            enc = tokenizer([r["prompt"] for r in batch], return_tensors="pt", padding=True, add_special_tokens=False)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            width = enc["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     eos_token_id=eos_id, pad_token_id=tokenizer.pad_token_id, use_cache=True)
            gen_batch = out[:, width:].cpu()
            del out, enc
            for row, g_ids in zip(batch, gen_batch):
                ids = g_ids.tolist()
                stopped = eos_id in ids
                trimmed = ids[: ids.index(eos_id)] if stopped else ids
                if tokenizer.pad_token_id != eos_id:
                    while trimmed and trimmed[-1] == tokenizer.pad_token_id:
                        trimmed.pop()
                total_toks += len(trimmed)
                text = tokenizer.decode(trimmed, skip_special_tokens=True)
                pred_ans, _ = extract_last_valid_boxed(text)
                gold, atype = row.get("final_answer"), row.get("answer_type", "boxed")
                ok_s = bool(atype == "boxed" and pred_ans and gold and answers_equivalent(pred_ans, gold, cache=strict_cache))
                ok_n = bool(atype == "boxed" and pred_ans and gold and answers_equivalent_normalized(pred_ans, gold, cache=norm_cache))
                rec = {
                    "index": row["_orig_idx"], "source": row.get("source"), "answer_type": atype,
                    "gold_answer": gold, "pred_answer": pred_ans, "has_boxed": pred_ans is not None,
                    "stopped_eos": stopped, "gen_tokens": len(trimmed),
                    "correct_strict": ok_s, "correct_norm": ok_n, "response": text,
                }
                preds.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            done = min(start + batch_size, len(sorted_rows))
            if done % (batch_size * 4) == 0 or done == len(sorted_rows):
                el = time.perf_counter() - t0
                print(f"  [{label}] {done:4d}/{len(sorted_rows)} ({el:6.1f}s, {total_toks/max(el,1e-6):5.1f} tok/s)", flush=True)

    preds.sort(key=lambda r: r["index"])
    return preds, summarize_predictions(preds, label, time.perf_counter() - t0, total_toks)


def build_comparison(base_preds: list[dict], sft_preds: list[dict], b_sum: dict, s_sum: dict, args: Any) -> tuple[dict, str]:
    paired = [(b, s) for b, s in zip(base_preds, sft_preds) if b["answer_type"] == "boxed" and b["gold_answer"]]
    nb = len(paired)

    def pair_stats(key: str) -> dict:
        so = sum((not b[key]) and s[key] for b, s in paired)
        bo = sum(b[key] and (not s[key]) for b, s in paired)
        return {
            "sft_only_correct": so, "base_only_correct": bo,
            "both_correct": sum(b[key] and s[key] for b, s in paired),
            "both_wrong": sum((not b[key]) and (not s[key]) for b, s in paired),
            "delta_pct": round(100.0 * (so - bo) / nb, 2) if nb else 0.0,
            "delta_ci95_pct": list(paired_diff_ci(so, bo, nb)),
            "mcnemar_p_two_sided": mcnemar_exact_p(so, bo),
        }

    sp, np_ = pair_stats("correct_strict"), pair_stats("correct_norm")
    groups = defaultdict(list)
    for pair in paired:
        groups[pair[0]["source"]].append(pair)
    by_src = {
        src: {
            "n_boxed": len(ps),
            "base_strict": sum(b["correct_strict"] for b, _ in ps), "sft_strict": sum(s["correct_strict"] for _, s in ps),
            "base_strict_pct": round(100.0 * sum(b["correct_strict"] for b, _ in ps) / len(ps), 1),
            "sft_strict_pct": round(100.0 * sum(s["correct_strict"] for _, s in ps) / len(ps), 1),
            "base_norm": sum(b["correct_norm"] for b, _ in ps), "sft_norm": sum(s["correct_norm"] for _, s in ps),
            "base_norm_pct": round(100.0 * sum(b["correct_norm"] for b, _ in ps) / len(ps), 1),
            "sft_norm_pct": round(100.0 * sum(s["correct_norm"] for _, s in ps) / len(ps), 1),
            "delta_norm_pct": round(100.0 * (sum(s["correct_norm"] for _, s in ps) - sum(b["correct_norm"] for b, _ in ps)) / len(ps), 1),
            "base_eos_pct": round(100.0 * sum(b["stopped_eos"] for b, _ in ps) / len(ps), 1),
            "sft_eos_pct": round(100.0 * sum(s["stopped_eos"] for _, s in ps) / len(ps), 1),
        }
        for src, ps in sorted(groups.items(), key=lambda kv: -len(kv[1]))
    }
    comp = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": str(args.base_model), "adapter": str(args.adapter),
        "eval_file": str(args.eval_file), "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size,
        "base": b_sum, "sft": s_sum, "pairwise_strict": sp, "pairwise_normalized": np_, "per_source_boxed": by_src,
    }
    md = [
        "# Base vs Finetuned Validation Audit\n",
        f"- **Eval file**: `{args.eval_file}` (`{len(base_preds)}` total, `{nb}` boxed scored)",
        f"- **Base**: `{args.base_model}` | **Adapter**: `{args.adapter}`",
        f"- **Decoding**: `do_sample=False`, `max_new_tokens={args.max_new_tokens}`, `batch_size={args.batch_size}`\n",
        "| Metric | Base (95% CI) | Finetuned (95% CI) | Delta (95% CI) |", "|---|---:|---:|---:|",
        f"| Strict (%) | {b_sum['strict_accuracy_pct']} {b_sum['strict_ci95_pct']} ({b_sum['strict_correct']}/{nb}) | {s_sum['strict_accuracy_pct']} {s_sum['strict_ci95_pct']} ({s_sum['strict_correct']}/{nb}) | {sp['delta_pct']:+.2f} {sp['delta_ci95_pct']} |",
        f"| Normalized (%) | {b_sum['norm_accuracy_pct']} {b_sum['norm_ci95_pct']} ({b_sum['norm_correct']}/{nb}) | {s_sum['norm_accuracy_pct']} {s_sum['norm_ci95_pct']} ({s_sum['norm_correct']}/{nb}) | {np_['delta_pct']:+.2f} {np_['delta_ci95_pct']} |",
        f"| `\\boxed{{}}` (boxed) | {b_sum['boxed_rate_on_boxed_pct']}% | {s_sum['boxed_rate_on_boxed_pct']}% | {s_sum['boxed_rate_on_boxed_pct'] - b_sum['boxed_rate_on_boxed_pct']:+.2f} pp |",
        f"| EOS Stop | {b_sum['eos_stop_rate_pct']}% | {s_sum['eos_stop_rate_pct']}% | {s_sum['eos_stop_rate_pct'] - b_sum['eos_stop_rate_pct']:+.2f} pp |",
        f"| Mean Tokens | {b_sum['mean_gen_tokens']} | {s_sum['mean_gen_tokens']} | {s_sum['mean_gen_tokens'] - b_sum['mean_gen_tokens']:+.1f} |",
        f"\nMcNemar: strict p=`{sp['mcnemar_p_two_sided']:.3e}`, norm p=`{np_['mcnemar_p_two_sided']:.3e}`\n",
        "| Source | n | Base Norm | SFT Norm | Δ (pp) | Base EOS | SFT EOS |", "|---|---:|---:|---:|---:|---:|---:|",
    ] + [
        f"| `{src}` | {st['n_boxed']} | {st['base_norm_pct']}% ({st['base_norm']}) | {st['sft_norm_pct']}% ({st['sft_norm']}) | {st['delta_norm_pct']:+.1f} | {st['base_eos_pct']}% | {st['sft_eos_pct']}% |"
        for src, st in by_src.items()
    ]
    return comp, "\n".join(md) + "\n"
