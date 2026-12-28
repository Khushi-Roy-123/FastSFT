#!/usr/bin/env python3
"""Controlled DoRA / QDoRA SFT ablation script (HF + PEFT, apples-to-apples with pilot_8gb_1k_v2)."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mathllm import PROJECT_DIR
from mathllm.sft_utils import (
    CompletionOnlyDataCollator,
    compute_warmup_steps,
    load_config,
    make_run_dir,
    persist_run_artifacts,
    tokenize_and_filter_completion_only,
    validate_local_model_dir,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=PROJECT_DIR / "configs" / "dora_8gb.yaml")
    p.add_argument("--mode", choices=["qdora", "dora"], required=True)
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--eval-steps", type=int, default=None)
    p.add_argument("--save-steps", type=int, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    cfg["mode"] = args.mode
    for k in ("max_steps", "eval_steps", "save_steps"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)

    model_path = PROJECT_DIR / cfg["base_model"]
    ok_m, issues = validate_local_model_dir(model_path)
    if not ok_m or not torch.cuda.is_available():
        raise RuntimeError(f"Precheck failed: model_ok={ok_m} ({issues}), cuda={torch.cuda.is_available()}")

    run_dir = make_run_dir(PROJECT_DIR / cfg["outputs_root"], args.mode, args.run_name)
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    if tokenizer.eos_token != cfg["eos_token"]:
        raise ValueError(f"Unexpected eos_token={tokenizer.eos_token!r}")
    tokenizer.pad_token = tokenizer.eos_token if tokenizer.pad_token is None else tokenizer.pad_token
    tokenizer.padding_side = "right"

    kw = {"device_map": {"": 0}, "low_cpu_mem_usage": True, "dtype": torch.bfloat16}
    if args.mode == "qdora":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
        )
    try:
        model = AutoModelForCausalLM.from_pretrained(str(model_path), **kw)
    except TypeError:
        kw["torch_dtype"] = kw.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(str(model_path), **kw)

    model.config.use_cache = False
    gc_kw = {"use_reentrant": False}
    if args.mode == "qdora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=gc_kw)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kw)
        model.enable_input_require_grads()

    model = get_peft_model(model, LoraConfig(
        r=int(cfg["r"]), lora_alpha=int(cfg["lora_alpha"]), lora_dropout=float(cfg["lora_dropout"]),
        bias=cfg["bias"], target_modules=list(cfg["target_modules"]), task_type="CAUSAL_LM", use_dora=True,
    ))
    model.print_trainable_parameters()

    ds = load_dataset("parquet", data_files={"train": str(PROJECT_DIR / cfg["train_file"]), "validation": str(PROJECT_DIR / cfg["val_file"])})
    tok = ds.map(
        tokenize_and_filter_completion_only, batched=True, remove_columns=ds["train"].column_names,
        fn_kwargs={"tokenizer": tokenizer, "prompt_col": cfg["prompt_column"], "response_col": cfg["response_column"],
                   "max_seq_length": int(cfg["max_seq_length"]), "completion_only_loss": bool(cfg["completion_only_loss"]),
                   "drop_overlength": bool(cfg["drop_overlength"])},
    )
    do_eval = int(cfg["eval_steps"]) > 0
    ta = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"), num_train_epochs=int(cfg["num_train_epochs"]), max_steps=int(cfg["max_steps"]),
        per_device_train_batch_size=int(cfg["per_device_train_batch_size"]), per_device_eval_batch_size=int(cfg["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]), learning_rate=float(cfg["learning_rate"]),
        lr_scheduler_type=cfg["lr_scheduler_type"], warmup_steps=compute_warmup_steps(int(cfg["max_steps"]), float(cfg["warmup_ratio"])),
        weight_decay=float(cfg["weight_decay"]), max_grad_norm=float(cfg["max_grad_norm"]), optim=cfg["optim"], bf16=bool(cfg["bf16"]),
        logging_steps=int(cfg["logging_steps"]), eval_strategy="steps" if do_eval else "no", eval_steps=int(cfg["eval_steps"]) if do_eval else None,
        save_strategy="steps", save_steps=int(cfg["save_steps"]), save_total_limit=int(cfg["save_total_limit"]),
        load_best_model_at_end=do_eval and int(cfg["max_steps"]) >= int(cfg["eval_steps"]), metric_for_best_model="eval_loss",
        greater_is_better=False, seed=int(cfg["seed"]), report_to="none", dataloader_num_workers=int(cfg["dataloader_num_workers"]),
        gradient_checkpointing=True, gradient_checkpointing_kwargs=gc_kw, label_names=["labels"],
    )
    extra = {"processing_class": tokenizer} if "processing_class" in inspect.signature(Trainer.__init__).parameters else {"tokenizer": tokenizer}
    trainer = Trainer(model=model, args=ta, train_dataset=tok["train"], eval_dataset=tok["validation"] if do_eval else None,
                      data_collator=CompletionOnlyDataCollator(tokenizer.pad_token_id), **extra)

    torch.cuda.reset_peak_memory_stats()
    try:
        res = trainer.train()
    except BaseException as exc:
        persist_run_artifacts(run_dir, status="failed", log_history=trainer.state.log_history, error=exc)
        raise

    model.save_pretrained(str(run_dir / "final_adapter"))
    tokenizer.save_pretrained(str(run_dir / "final_adapter"))
    peak = {"peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3)}
    persist_run_artifacts(run_dir, "completed", peak_mem=peak, log_history=trainer.state.log_history,
                          train_metrics=res.metrics, best_model_checkpoint=trainer.state.best_model_checkpoint,
                          best_metric=trainer.state.best_metric)
    print(json.dumps({**res.metrics, **peak}, indent=2))


if __name__ == "__main__":
    main()
