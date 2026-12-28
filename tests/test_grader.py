#!/usr/bin/env python3
"""Unit tests for the improved benchmark grader and statistical helpers."""

import importlib.util
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pipe = _load("pipe_mod_g", "scripts/02_clean_dedup_format_split.py")
bench = _load("bench_mod_g", "scripts/04_benchmark_base_vs_sft.py")


def test_normalized_grader_true_positives():
    # Text/font wrappers
    assert bench.answers_equivalent_normalized("A", r"\text{A}", pipe)
    assert bench.answers_equivalent_normalized(r"\text{B}", "B", pipe)
    assert bench.answers_equivalent_normalized(r"\mathrm{C}", r"\textbf{C}", pipe)
    # Escaped currency & thousands separators
    assert bench.answers_equivalent_normalized("1397.50", r"\$1,397.50", pipe)
    assert bench.answers_equivalent_normalized("1397.5", r"\$1397.50", pipe)
    # Percentages
    assert bench.answers_equivalent_normalized("15%", r"15\%", pipe)
    assert bench.answers_equivalent_normalized("0.15", r"15\%", pipe)
    assert bench.answers_equivalent_normalized(r"\frac{3}{20}", "15%", pipe)
    # Variable prefix & degrees
    assert bench.answers_equivalent_normalized("33", "x = 33", pipe)
    assert bench.answers_equivalent_normalized("30", r"30^\circ", pipe)
    # SymPy e/exp, implicit mult, i
    assert bench.answers_equivalent_normalized("exp(2)", "e^2", pipe)
    assert bench.answers_equivalent_normalized("2x + 1", "2*x + 1", pipe)
    assert bench.answers_equivalent_normalized("2i", "2*i", pipe)
    assert bench.answers_equivalent_normalized(r"2\sqrt{3}", r"\sqrt{12}", pipe)
    # Element-wise tuples
    assert bench.answers_equivalent_normalized("(0.5, 2)", r"(\frac{1}{2}, 2)", pipe)
    # MCQ label prefix matching
    assert bench.answers_equivalent_normalized("C", r"\mathrm{(C)}\ x\heartsuit 0 = x", pipe)


def test_normalized_grader_rejects_false_positives():
    assert not bench.answers_equivalent_normalized("15", r"15\%", pipe)  # 100x wrong
    assert not bench.answers_equivalent_normalized("D", r"\mathrm{(C)}\ x\heartsuit 0 = x", pipe)
    assert not bench.answers_equivalent_normalized("(3, 6)", "(6, 3)", pipe)
    assert not bench.answers_equivalent_normalized("(3, 6)", "[3, 6]", pipe)
    assert not bench.answers_equivalent_normalized("14", "-10", pipe)
    assert not bench.answers_equivalent_normalized(r"\frac{9}{4}", "3", pipe)


def test_stats_helpers():
    lo, hi = bench.wilson_ci(30, 99)
    assert 20.0 < lo < 30.3 < hi < 41.0
    p = bench.mcnemar_exact_p(25, 3)
    assert p < 0.0001
    dlo, dhi = bench.paired_diff_ci(25, 3, 99)
    assert dlo > 0 and dhi > 22.22 > dlo
