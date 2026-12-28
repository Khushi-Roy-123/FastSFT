"""Statistical helpers for paired benchmark comparisons."""

from __future__ import annotations

import json
import math
from pathlib import Path

Z_95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def mcnemar_exact_p(a_only: int, b_only: int) -> float:
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def paired_diff_ci(a_only: int, b_only: int, n: int, z: float = Z_95) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    diff = (a_only - b_only) / n
    var = max(0.0, ((a_only + b_only) / n - diff * diff) / n)
    half = z * math.sqrt(var)
    return (round(100.0 * (diff - half), 2), round(100.0 * (diff + half), 2))


def compare_paired(new_preds: list[dict], ref_path: Path) -> dict:
    ref_map = {r["index"]: r for r in (json.loads(l) for l in ref_path.read_text().splitlines() if l.strip())}
    new_map = {r["index"]: r for r in new_preds}
    keys = sorted(set(ref_map) & set(new_map))
    out = {}
    for metric in ("correct_strict", "correct_norm"):
        both = sum(new_map[k][metric] and ref_map[k][metric] for k in keys)
        new_only = sum(new_map[k][metric] and not ref_map[k][metric] for k in keys)
        ref_only = sum(not new_map[k][metric] and ref_map[k][metric] for k in keys)
        out[metric] = {
            "n": len(keys), "new_only": new_only, "ref_only": ref_only,
            "both": both, "neither": len(keys) - both - new_only - ref_only,
            "delta_pp": round(100.0 * (new_only - ref_only) / len(keys), 2) if keys else 0.0,
            "delta_ci95_pp": list(paired_diff_ci(new_only, ref_only, len(keys))),
            "mcnemar_p": mcnemar_exact_p(new_only, ref_only),
        }
    return out
