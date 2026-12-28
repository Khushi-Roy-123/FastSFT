"""Verifiable math rewards for GRPO, reusing the existing eval grader."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
_PIPE = None
_EVAL = None
_CACHE: dict[tuple[str, str], bool] = {}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _helpers():
    global _PIPE, _EVAL
    if _PIPE is None:
        _PIPE = _load_module("pipe_mod", PROJECT_DIR / "scripts" / "02_clean_dedup_format_split.py")
        _EVAL = _load_module("eval_mod", PROJECT_DIR / "scripts" / "04_benchmark_base_vs_sft.py")
    return _PIPE, _EVAL


def _extract_text(completion) -> str:
    """Handle both plain string and chat-message list completions from TRL."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        return str(completion[-1].get("content", ""))
    return str(completion)


def correctness_reward(completions, answer, **kwargs) -> list[float]:
    """1.0 if last valid \\boxed{} answer matches gold (normalized), else 0.0."""
    pipe, ev = _helpers()
    rewards = []
    for comp, gold in zip(completions, answer):
        text = _extract_text(comp)
        pred, _ = pipe.extract_last_valid_boxed(text)
        ok = bool(pred and gold and ev.answers_equivalent_normalized(pred, str(gold), pipe, cache=_CACHE))
        rewards.append(1.0 if ok else 0.0)
    return rewards


def format_reward(completions, **kwargs) -> list[float]:
    """1.0 if completion contains a valid \\boxed{...} answer, else 0.0 (weighted in config)."""
    pipe, _ = _helpers()
    rewards = []
    for comp in completions:
        pred, _ = pipe.extract_last_valid_boxed(_extract_text(comp))
        rewards.append(1.0 if pred else 0.0)
    return rewards
