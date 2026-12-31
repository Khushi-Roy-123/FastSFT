"""Build a clean, unseen, balanced prompt set for GRPO from train.parquet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from mathllm.math_text import norm_math_safe

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Mix skewed toward medium difficulty where 1.5B SFT gets mixed rollout rewards (best GRPO signal)
SOURCE_QUOTAS = {
    "orca_math": 550,
    "synthetic_math": 500,
    "synthetic_amc": 300,
    "cn_k12": 300,
    "math": 150,
    "gsm8k": 100,
    "olympiads": 100,
}


def build_rl_dataset(
    output: Path,
    max_prompt_tokens: int,
    seed: int,
    exclude_rl: list[Path] | None = None,
    quotas: dict[str, int] | None = None,
) -> None:
    quotas = quotas or SOURCE_QUOTAS
    sft_dir = PROJECT_DIR / "data" / "sft"
    train = pd.read_parquet(
        sft_dir / "train.parquet",
        columns=["source", "answer_type", "problem", "solution", "final_answer", "prompt"],
    )
    excluded = set()
    for name in ("train_50k.parquet", "val.parquet", "test.parquet"):
        excluded.update(norm_math_safe(p) for p in pd.read_parquet(sft_dir / name, columns=["problem"])["problem"])

    excluded_prompts = set()
    for rl_path in exclude_rl or []:
        excluded_prompts.update(norm_math_safe(p) for p in pd.read_parquet(rl_path, columns=["prompt"])["prompt"])

    # Keep only unseen, boxed, non-omitted, non-MCQ problems (normalized to catch formatting dups)
    df = train[~train["problem"].map(norm_math_safe).isin(excluded)]
    if excluded_prompts:
        df = df[~df["prompt"].map(norm_math_safe).isin(excluded_prompts)]
    df = df[(df["answer_type"] == "boxed") & df["final_answer"].notna()].copy()
    df = df[~df["solution"].str.contains("Explanation is omitted", case=False, na=False)]
    df = df[~df["final_answer"].str.strip().str.fullmatch(r"\\text\{[A-E]\}|[A-E]", na=False)]

    # Sample slightly above quota first so token-length filtering leaves enough rows
    parts = []
    for src, quota in quotas.items():
        sub = df[df["source"] == src]
        parts.append(sub.sample(n=min(len(sub), int(quota * 1.4)), random_state=seed))
    cand = pd.concat(parts, ignore_index=True)

    tok = AutoTokenizer.from_pretrained(PROJECT_DIR / "models" / "Qwen2.5-1.5B")
    lengths = [len(ids) for ids in tok(cand["prompt"].tolist(), add_special_tokens=False)["input_ids"]]
    cand["prompt_tokens"] = lengths
    cand = cand[cand["prompt_tokens"] <= max_prompt_tokens]

    # Trim each source back to its exact quota and shuffle
    final_parts = []
    for src, quota in quotas.items():
        sub = cand[cand["source"] == src]
        final_parts.append(sub.sample(n=min(len(sub), quota), random_state=seed))
    out_df = pd.concat(final_parts, ignore_index=True).sample(frac=1.0, random_state=seed)
    out_df = out_df[["prompt", "final_answer", "source", "prompt_tokens"]].rename(columns={"final_answer": "answer"})

    output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(output, index=False)
    print(f"Saved {len(out_df)} unseen RL prompts -> {output} (excluded_rl_prompts={len(excluded_prompts)})")
    print(out_df["source"].value_counts().to_string())
    print(f"Prompt tokens: mean={out_df['prompt_tokens'].mean():.1f}, max={out_df['prompt_tokens'].max()}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=PROJECT_DIR / "data" / "rl" / "grpo_train.parquet")
    p.add_argument("--max-prompt-tokens", type=int, default=384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exclude-rl", type=Path, nargs="*", default=[], help="Earlier RL parquet(s) to exclude by prompt")
    p.add_argument("--quotas", type=str, default=None, help="Optional JSON dict overriding SOURCE_QUOTAS")
    args = p.parse_args()
    quotas = json.loads(args.quotas) if args.quotas else None
    build_rl_dataset(args.output, args.max_prompt_tokens, args.seed, args.exclude_rl, quotas)


if __name__ == "__main__":
    main()
