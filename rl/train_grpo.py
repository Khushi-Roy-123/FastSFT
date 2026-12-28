"""Minimal, clean GRPO training script using Unsloth QLoRA + TRL GRPOTrainer."""

import unsloth  # must be imported before trl/transformers/peft

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml
from datasets import Dataset
from peft import PeftModel
from trl import GRPOConfig, GRPOTrainer
from unsloth import FastLanguageModel

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from rl.rewards import correctness_reward, format_reward  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=PROJECT_DIR / "configs" / "grpo_8gb.yaml")
    p.add_argument("--run-name", type=str, default="grpo_1ep_sft_250")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--sft-adapter", type=str, default=None)
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.sft_adapter is not None:
        cfg["sft_adapter"] = args.sft_adapter

    out_dir = PROJECT_DIR / cfg["outputs_root"] / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    df = pd.read_parquet(PROJECT_DIR / cfg["train_data"])
    train_ds = Dataset.from_pandas(df[["prompt", "answer", "source"]], preserve_index=False)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(PROJECT_DIR / cfg["base_model"]),
        max_seq_length=cfg["max_seq_length"],
        load_in_4bit=True,
        dtype=None,
    )
    tokenizer.padding_side = "left"

    adapter_path = PROJECT_DIR / cfg["sft_adapter"]
    model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
    model.print_trainable_parameters()

    grpo_args = GRPOConfig(
        output_dir=str(out_dir / "checkpoints"),
        max_steps=cfg["max_steps"],
        num_generations=cfg["num_generations"],
        max_completion_length=cfg["max_completion_length"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=float(cfg["learning_rate"]),
        lr_scheduler_type=cfg["lr_scheduler_type"],
        warmup_steps=cfg["warmup_steps"],
        beta=float(cfg["beta"]),
        temperature=float(cfg["temperature"]),
        top_p=float(cfg["top_p"]),
        optim=cfg["optim"],
        bf16=True,
        max_grad_norm=float(cfg["max_grad_norm"]),
        loss_type=cfg["loss_type"],
        mask_truncated_completions=cfg["mask_truncated_completions"],
        scale_rewards=cfg["scale_rewards"],
        reward_weights=cfg["reward_weights"],
        logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        use_vllm=False,
        seed=cfg["seed"],
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[correctness_reward, format_reward],
        args=grpo_args,
        train_dataset=train_ds,
    )
    result = trainer.train()

    final_dir = out_dir / "final_adapter"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    metrics = {
        **result.metrics,
        "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Done! Adapter saved to {final_dir}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
