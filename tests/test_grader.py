#!/usr/bin/env python3
"""Unit tests for the improved benchmark grader and statistical helpers."""

from mathllm.math_text import answers_equivalent_normalized
from mathllm.stats import mcnemar_exact_p, paired_diff_ci, wilson_ci


def test_normalized_grader_true_positives():
    # Text/font wrappers
    assert answers_equivalent_normalized("A", r"\text{A}")
    assert answers_equivalent_normalized(r"\text{B}", "B")
    assert answers_equivalent_normalized(r"\mathrm{C}", r"\textbf{C}")
    # Escaped currency & thousands separators
    assert answers_equivalent_normalized("1397.50", r"\$1,397.50")
    assert answers_equivalent_normalized("1397.5", r"\$1397.50")
    # Percentages
    assert answers_equivalent_normalized("15%", r"15\%")
    assert answers_equivalent_normalized("0.15", r"15\%")
    assert answers_equivalent_normalized(r"\frac{3}{20}", "15%")
    # Variable prefix & degrees
    assert answers_equivalent_normalized("33", "x = 33")
    assert answers_equivalent_normalized("30", r"30^\circ")
    # SymPy e/exp, implicit mult, i
    assert answers_equivalent_normalized("exp(2)", "e^2")
    assert answers_equivalent_normalized("2x + 1", "2*x + 1")
    assert answers_equivalent_normalized("2i", "2*i")
    assert answers_equivalent_normalized(r"2\sqrt{3}", r"\sqrt{12}")
    # Element-wise tuples
    assert answers_equivalent_normalized("(0.5, 2)", r"(\frac{1}{2}, 2)")
    # MCQ label prefix matching
    assert answers_equivalent_normalized("C", r"\mathrm{(C)}\ x\heartsuit 0 = x")


def test_normalized_grader_rejects_false_positives():
    assert not answers_equivalent_normalized("15", r"15\%")  # 100x wrong
    assert not answers_equivalent_normalized("D", r"\mathrm{(C)}\ x\heartsuit 0 = x")
    assert not answers_equivalent_normalized("(3, 6)", "(6, 3)")
    assert not answers_equivalent_normalized("(3, 6)", "[3, 6]")
    assert not answers_equivalent_normalized("14", "-10")
    assert not answers_equivalent_normalized(r"\frac{9}{4}", "3")


def test_stats_helpers():
    lo, hi = wilson_ci(30, 99)
    assert 20.0 < lo < 30.3 < hi < 41.0
    p = mcnemar_exact_p(25, 3)
    assert p < 0.0001
    dlo, dhi = paired_diff_ci(25, 3, 99)
    assert dlo > 0 and dhi > 22.22 > dlo
