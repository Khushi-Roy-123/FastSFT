"""Unit tests for RLVR reward functions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rl.rewards import correctness_reward, format_reward


def test_correctness_reward_normalized():
    comps = [
        r"Therefore the price is $\boxed{\$57,500}$.",
        r"We get $\boxed{\frac{3}{20}}$.",
        r"So the answer is $\boxed{42}$.",
        r"No boxed answer here, just 18.",
    ]
    golds = ["57500", "15%", "43", "18"]
    assert correctness_reward(comps, golds) == [1.0, 1.0, 0.0, 0.0]


def test_format_reward():
    comps = [
        r"Final: \boxed{7}",
        "Final: 7",
        r"Broken \boxed{",
    ]
    assert format_reward(comps) == [1.0, 0.0, 0.0]
