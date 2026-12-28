#!/usr/bin/env python3
"""Controlled DoRA / QDoRA SFT ablation script (HF + PEFT, apples-to-apples with pilot_8gb_1k_v2)."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _load_sft_helpers():
    spec = importlib.util.spec_from_file_location("sft_mod", PROJECT_DIR / "scripts" / "03_train_qlora_unsloth.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sft_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=PROJECT_DIR / "configs" / "dora_8gb.yaml")
    p.add_argument("--mode", choices=["qdora", "dora"], required=True)
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--eval-steps", type=int, default=None)
    p.add_argument("--save-steps", type=int, default=None)
    args = p.parse_args()

    sft = _load_sft_helpers()
    cfg = yaml.safe_load(args.config.read_text())
    cfg["mode"] = args.mode
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.eval_steps is not None:
        cfg["eval_steps"] = args.eval_steps
    if args.save_steps is not None:
        cfg["save_steps"] = args.save_steps

    model_path = PROJECT_DIR / cfg["base_model"]
    ok_model, issues = sft.validate_local_model_dir(model_path)
    if not ok_model:
        raise RuntimeError(f"Model validation failed: {issues}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")

    run_dir = sft.make_run_dir(PROJECT_DIR / cfg["outputs_root"], args.mode, args.run_name)
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"[{args.mode.upper()}] Run dir: {run_dir}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    if tokenizer.eos_token != cfg["eos_token"]:
        raise ValueError(f"Expected eos_token={cfg['eos_token']!r}, got {tokenizer.eos_token!r}")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_kwargs = {"device_map": {"": 0}, "low_cpu_mem_usage": True}
    if args.mode == "qdora":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        load_kwargs["dtype"] = torch.bfloat16
    else:
        load_kwargs["dtype"] = torch.bfloat16

    try:
        model = AutoModelForCausalLM.from_pretrained(str(model_path), **load_kwargs)
    except TypeError:
        load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(str(model_path), **load_kwargs)

    model.config.use_cache = False
    gc_kwargs = {"use_reentrant": False}
    if args.mode == "qdora":
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs=gc_kwargs,
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
        model.enable_input_require_grads()

    peft_cfg = LoraConfig(
        r=int(cfg["r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        bias=cfg["bias"],
        target_modules=list(cfg["target_modules"]),
        task_type="CAUSAL_LM",
        use_dora=True,
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    ds = load_dataset(
        "parquet",
        data_files={
            "train": str(PROJECT_DIR / cfg["train_file"]),
            "validation": str(PROJECT_DIR / cfg["val_file"]),
        },
    )
    tokenized = ds.map(
        sft.tokenize_and_filter_completion_only,
        fn_kwargs={
            "tokenizer": tokenizer,
            "prompt_col": cfg["prompt_column"],
            "response_col": cfg["response_column"],
            "max_seq_length": int(cfg["max_seq_length"]),
            "completion_only_loss": bool(cfg["completion_only_loss"]),
            "drop_overlength": bool(cfg["drop_overlength"]),
        },
        batched=True,
        remove_columns=ds["train"].column_names,
        desc="Tokenizing (completion-only loss, drop overlength)",
    )
    print(f"Tokenized train={len(tokenized['train']):,}, val={len(tokenized['validation']):,}")

    warmup_steps = sft.compute_warmup_steps(int(cfg["max_steps"]), float(cfg["warmup_ratio"]))
    ta_kwargs = {
        "output_dir": str(run_dir / "checkpoints"),
        "num_train_epochs": int(cfg["num_train_epochs"]),
        "max_steps": int(cfg["max_steps"]),
        "per_device_train_batch_size": int(cfg["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(cfg["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": int(cfg["gradient_accumulation_steps"]),
        "learning_rate": float(cfg["learning_rate"]),
        "lr_scheduler_type": cfg["lr_scheduler_type"],
        "warmup_steps": warmup_steps,
        "weight_decay": float(cfg["weight_decay"]),
        "max_grad_norm": float(cfg["max_grad_norm"]),
        "optim": cfg["optim"],
        "bf16": bool(cfg["bf16"]),
        "fp16": False,
        "logging_steps": int(cfg["logging_steps"]),
        "eval_strategy": "steps" if int(cfg["eval_steps"]) > 0 else "no",
        "eval_steps": int(cfg["eval_steps"]) if int(cfg["eval_steps"]) > 0 else None,
        "save_strategy": "steps",
        "save_steps": int(cfg["save_steps"]),
        "save_total_limit": int(cfg["save_total_limit"]),
        "load_best_model_at_end": int(cfg["eval_steps"]) > 0 and int(cfg["max_steps"]) >= int(cfg["eval_steps"]),
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "seed": int(cfg["seed"]),
        "report_to": "none",
        "dataloader_num_workers": int(cfg["dataloader_num_workers"]),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": gc_kwargs,
        "remove_unused_columns": True,
        "label_names": ["labels"],
    }
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_extra = {"processing_class": tokenizer}
    else:
        trainer_extra = {"tokenizer": tokenizer}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**ta_kwargs),
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"] if int(cfg["eval_steps"]) > 0 else None,
        data_collator=sft.CompletionOnlyDataCollator(pad_token_id=tokenizer.pad_token_id),
        **trainer_extra,
    )

    torch.cuda.reset_peak_memory_stats()
    try:
        result = trainer.train()
    except BaseException as exc:
        sft.persist_run_artifacts(run_dir, status="failed", log_history=trainer.state.log_history, error=exc)
        raise

    final_dir = run_dir / "final_adapter"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    peak_mem = {
        "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
    }
    sft.persist_run_artifacts(
        run_dir,
        status="completed",
        peak_mem=peak_mem,
        log_history=trainer.state.log_history,
        train_metrics=result.metrics,
        best_model_checkpoint=trainer.state.best_model_checkpoint,
        best_metric=trainer.state.best_metric,
    )
    print(f"Done! Adapter saved to {final_dir}")
    print(json.dumps({**result.metrics, **peak_mem}, indent=2))


if __name__ == "__main__":
    main()
