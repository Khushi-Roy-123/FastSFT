"""Verifiable math rewards for GRPO, reusing the shared mathllm grader."""

from __future__ import annotations

from functools import lru_cache

from mathllm.math_text import answers_equivalent_normalized, extract_last_valid_boxed


@lru_cache(maxsize=8192)
def _equiv_cached(pred: str, gold: str) -> bool:
    return bool(answers_equivalent_normalized(pred, gold))


def _extract_text(completion) -> str:
    """Handle both plain string and chat-message list completions from TRL."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        return str(completion[-1].get("content", ""))
    return str(completion)


def correctness_reward(completions, answer, **kwargs) -> list[float]:
    """1.0 if last valid \\boxed{} answer matches gold (normalized), else 0.0."""
    rewards = []
    for comp, gold in zip(completions, answer):
        pred, _ = extract_last_valid_boxed(_extract_text(comp))
        ok = bool(pred and gold and _equiv_cached(pred, str(gold)))
        rewards.append(1.0 if ok else 0.0)
    return rewards


def format_reward(completions, **kwargs) -> list[float]:
    """1.0 if completion contains a valid \\boxed{...} answer, else 0.0 (weighted in config)."""
    rewards = []
    for comp in completions:
        pred, _ = extract_last_valid_boxed(_extract_text(comp))
        rewards.append(1.0 if pred else 0.0)
    return rewards
