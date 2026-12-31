#!/usr/bin/env python3
"""Step 7 (v2): Unsloth + 4-bit QLoRA SFT trainer for Qwen2.5-1.5B."""

from __future__ import annotations

import argparse
import inspect
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import yaml

from mathllm import PROJECT_DIR
from mathllm.math_text import file_sha256
from mathllm.sft_utils import (
    REQUIRED_MODEL_FILES,
    REQUIRED_PACKAGES,
    CompletionOnlyDataCollator,
    collect_package_versions,
    compute_warmup_steps,
    load_config,
    make_run_dir,
    persist_run_artifacts,
    probe_cuda_environment,
    select_precision,
    tokenize_and_filter_completion_only,
    validate_local_model_dir,
    validate_safetensors_file,
)

DEFAULT_CONFIG = PROJECT_DIR / "configs" / "qlora_pilot_8gb.yaml"


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_DIR / path


def verify_dry_run(cfg: dict) -> int:
    import pyarrow.parquet as pq

    ok_m, m_issues = validate_local_model_dir(_resolve_path(cfg["model"]["name_or_path"]))
    print(f"Model check: {'PASS' if ok_m else 'FAIL'} {m_issues}")
    ok_d = True
    for k in ("train_file", "val_file", "test_file"):
        p = _resolve_path(cfg["data"][k])
        if not p.exists():
            print(f"  MISSING {k}: {p}")
            ok_d = False
        else:
            pf = pq.ParquetFile(p)
            print(f"  PASS {k:10s}: {p.name} ({pf.metadata.num_rows:,} rows)")
    vers = collect_package_versions()
    missing = [p for p in REQUIRED_PACKAGES if vers.get(p) == "NOT_INSTALLED"]
    cuda = probe_cuda_environment(pkg_versions=vers)
    ok_c = bool(cuda["cuda_available"]) and not (cuda["compute_capability"] == "12.0" and not cuda["sm_120_supported"])
    print(f"Packages missing: {missing} | CUDA: {cuda['gpu_name']} (sm_120={cuda['sm_120_supported']})")
    return 0 if (ok_m and ok_d and not missing and ok_c) else 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--train-file", type=str, default=None)
    p.add_argument("--val-file", type=str, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    for attr, key in (("train_file", "train_file"), ("val_file", "val_file")):
        if getattr(args, attr):
            cfg["data"][key] = getattr(args, attr)
    if args.max_steps is not None:
        cfg["training"]["max_steps"] = args.max_steps
    if args.dry_run:
        raise SystemExit(verify_dry_run(cfg))

    m_cfg, l_cfg, d_cfg, t_cfg, s_cfg = cfg["model"], cfg["lora"], cfg["data"], cfg["training"], cfg["saving"]
    model_path = _resolve_path(m_cfg["name_or_path"])
    ok_m, issues = validate_local_model_dir(model_path)
    if not ok_m:
        raise RuntimeError(f"Model validation failed: {issues}")

    # Import Unsloth FIRST before transformers / datasets / peft / torch
    from unsloth import FastLanguageModel, is_bfloat16_supported
    import torch
    from datasets import load_dataset
    from transformers import Trainer, TrainingArguments

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")

    run_dir = make_run_dir(
        _resolve_path(cfg.get("run", {}).get("outputs_root", PROJECT_DIR / "outputs" / "runs")),
        cfg.get("run", {}).get("name_prefix", "qlora"),
        args.run_name,
    )
    max_seq = int(m_cfg["max_seq_length"])
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(model_path), max_seq_length=max_seq, dtype=m_cfg.get("dtype"),
        load_in_4bit=bool(m_cfg.get("load_in_4bit", True)), trust_remote_code=bool(m_cfg.get("trust_remote_code", False)),
    )
    if tokenizer.eos_token != d_cfg.get("eos_token", "<|endoftext|>"):
        raise ValueError(f"Unexpected eos_token: {tokenizer.eos_token!r}")
    tokenizer.pad_token = tokenizer.eos_token if tokenizer.pad_token is None else tokenizer.pad_token
    tokenizer.padding_side = "right"

    model = FastLanguageModel.get_peft_model(
        model, r=int(l_cfg["r"]), target_modules=list(l_cfg["target_modules"]), lora_alpha=int(l_cfg["lora_alpha"]),
        lora_dropout=float(l_cfg["lora_dropout"]), bias=l_cfg["bias"], use_gradient_checkpointing=l_cfg["use_gradient_checkpointing"],
        random_state=int(l_cfg.get("random_state", 42)), use_rslora=bool(l_cfg.get("use_rslora", False)), loftq_config=l_cfg.get("loftq_config"),
    )
    model.print_trainable_parameters()

    train_p, val_p = _resolve_path(d_cfg["train_file"]), _resolve_path(d_cfg["val_file"])
    ds = load_dataset("parquet", data_files={"train": str(train_p), "validation": str(val_p)})
    tok = ds.map(
        tokenize_and_filter_completion_only, batched=True, remove_columns=ds["train"].column_names,
        fn_kwargs={"tokenizer": tokenizer, "prompt_col": d_cfg["prompt_column"], "response_col": d_cfg["response_column"],
                   "max_seq_length": max_seq, "completion_only_loss": bool(d_cfg.get("completion_only_loss", True)),
                   "drop_overlength": bool(d_cfg.get("drop_overlength", True))},
    )
    use_bf16, use_fp16 = select_precision(t_cfg.get("bf16", True), t_cfg.get("fp16", False), is_bfloat16_supported())
    eff_bs = int(t_cfg["per_device_train_batch_size"]) * int(t_cfg["gradient_accumulation_steps"])
    planned = int(t_cfg["max_steps"]) if int(t_cfg["max_steps"]) > 0 else max(1, math.ceil(len(tok["train"]) / eff_bs)) * int(t_cfg["num_train_epochs"])
    warmup = compute_warmup_steps(planned, float(t_cfg.get("warmup_ratio", 0.05)), t_cfg.get("warmup_steps"))

    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run_dir / "run_manifest.json").write_text(json.dumps({
        "run_dir": str(run_dir), "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "precision": {"bf16": use_bf16, "fp16": use_fp16}, "packages": collect_package_versions(),
        "dataset": {"train_sha256": file_sha256(train_p), "val_sha256": file_sha256(val_p),
                    "kept_train": len(tok["train"]), "kept_val": len(tok["validation"])},
        "schedule": {"effective_batch_size": eff_bs, "planned_steps": planned, "warmup_steps": warmup},
    }, indent=2))

    ta_kw = {
        "output_dir": str(run_dir / "checkpoints"), "num_train_epochs": t_cfg["num_train_epochs"],
        "max_steps": int(t_cfg["max_steps"]), "per_device_train_batch_size": int(t_cfg["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(t_cfg["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": int(t_cfg["gradient_accumulation_steps"]), "learning_rate": float(t_cfg["learning_rate"]),
        "lr_scheduler_type": t_cfg["lr_scheduler_type"], "warmup_steps": warmup, "weight_decay": float(t_cfg["weight_decay"]),
        "max_grad_norm": float(t_cfg["max_grad_norm"]), "optim": t_cfg["optim"], "bf16": use_bf16, "fp16": use_fp16,
        "length_column_name": "length", "logging_steps": int(t_cfg["logging_steps"]), "eval_strategy": t_cfg["eval_strategy"],
        "eval_steps": int(t_cfg["eval_steps"]), "save_strategy": t_cfg["save_strategy"], "save_steps": int(t_cfg["save_steps"]),
        "save_total_limit": int(t_cfg["save_total_limit"]), "load_best_model_at_end": bool(t_cfg["load_best_model_at_end"]),
        "metric_for_best_model": t_cfg["metric_for_best_model"], "greater_is_better": bool(t_cfg["greater_is_better"]),
        "seed": int(t_cfg["seed"]), "report_to": t_cfg["report_to"], "dataloader_num_workers": int(t_cfg.get("dataloader_num_workers", 2)),
    }
    if "group_by_length" in inspect.signature(TrainingArguments.__init__).parameters:
        ta_kw["group_by_length"] = bool(t_cfg.get("group_by_length", False))

    trainer = Trainer(model=model, args=TrainingArguments(**ta_kw), train_dataset=tok["train"],
                      eval_dataset=tok["validation"], data_collator=CompletionOnlyDataCollator(tokenizer.pad_token_id))
    torch.cuda.reset_peak_memory_stats()
    persist_run_artifacts(run_dir, status="running")
    stats, err = None, None
    try:
        stats = trainer.train()
    except BaseException as exc:
        err = exc
        raise
    finally:
        peak = {"max_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
                "max_memory_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3)}
        persist_run_artifacts(run_dir, "failed" if err else "training_finished_saving", peak_mem=peak,
                              log_history=list(trainer.state.log_history), train_metrics=stats.metrics if stats else None,
                              best_model_checkpoint=trainer.state.best_model_checkpoint, best_metric=trainer.state.best_metric, error=err)

    if s_cfg.get("save_lora_adapter", True):
        model.save_pretrained(str(run_dir / "final_adapter"))
        tokenizer.save_pretrained(str(run_dir / "final_adapter"))
    if s_cfg.get("save_merged_16bit", False):
        model.save_pretrained_merged(str(run_dir / "merged_16bit"), tokenizer, save_method="merged_16bit")
    persist_run_artifacts(run_dir, status="completed")
    print(f"Completed! Peak VRAM: {peak['max_memory_allocated_gb']} GB alloc / {peak['max_memory_reserved_gb']} GB res")


if __name__ == "__main__":
    main()
