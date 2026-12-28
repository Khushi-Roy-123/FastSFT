#!/usr/bin/env python3
"""
Step 7 (Remediated v2): Unsloth + QLoRA training setup for Qwen2.5-1.5B on NuminaMath-CoT SFT data.

Key remediations:
  - Validates local model completeness (required files, no .incomplete artifacts, safetensors header/offsets).
  - Imports `unsloth` FIRST before `transformers`, `datasets`, `peft`, or `torch` during training.
  - Drops overlength examples instead of silently truncating final answers and EOS tokens.
  - Enforces EOS token presence on every kept completion (even when pad_token_id == eos_token_id).
  - Fixes fp16/bf16 precision selection and computes integer warmup_steps.
  - Writes non-overwriting timestamped run directories containing resolved config, dataset manifest,
    package versions, full log_history, peak VRAM stats, eval summary, and checkpoints.

Usage:
  python scripts/03_train_qlora_unsloth.py --config configs/qlora_pilot_8gb.yaml --dry-run
  python scripts/03_train_qlora_unsloth.py --config configs/qlora_pilot_8gb.yaml --max-steps 20
"""

import argparse
import hashlib
import importlib
import json
import math
import struct
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "qlora_pilot_8gb.yaml"

REQUIRED_MODEL_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json")


def load_config(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def validate_safetensors_file(path: Path) -> list[str]:
    """Validate safetensors header length, JSON structure, and exact byte size without loading weights."""
    issues: list[str] = []
    if not path.exists():
        return [f"missing weight file: {path.name}"]
    size = path.stat().st_size
    if size < 16:
        return [f"corrupt/truncated safetensors (size={size} bytes): {path.name}"]
    try:
        with open(path, "rb") as f:
            header_len_bytes = f.read(8)
            header_len = struct.unpack("<Q", header_len_bytes)[0]
            if header_len == 0 or 8 + header_len > size:
                return [f"invalid safetensors header_len={header_len} for size={size}: {path.name}"]
            header = json.loads(f.read(header_len).decode("utf-8"))
        max_end = 0
        tensor_count = 0
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            offsets = meta.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                issues.append(f"invalid data_offsets for tensor {key!r} in {path.name}")
                continue
            tensor_count += 1
            if offsets[1] > max_end:
                max_end = offsets[1]
        if tensor_count == 0:
            issues.append(f"safetensors contains zero tensors: {path.name}")
        expected_size = 8 + header_len + max_end
        if size != expected_size:
            issues.append(f"safetensors size mismatch in {path.name}: actual={size}, expected={expected_size}")
    except Exception as exc:
        issues.append(f"failed to parse safetensors header in {path.name}: {exc}")
    return issues


def validate_local_model_dir(model_dir: Path, min_total_bytes: int = 2_500_000_000) -> tuple[bool, list[str]]:
    """Validate local model directory completeness and weight integrity."""
    issues: list[str] = []
    if not model_dir.exists():
        return False, [f"model directory does not exist: {model_dir}"]
    if not model_dir.is_dir():
        return False, [f"model path is not a directory: {model_dir}"]

    for fname in REQUIRED_MODEL_FILES:
        if not (model_dir / fname).is_file():
            issues.append(f"missing required file: {fname}")

    # Detect active/incomplete Hugging Face downloads
    dl_cache = model_dir / ".cache" / "huggingface" / "download"
    if dl_cache.exists():
        incomplete = sorted(p.name for p in dl_cache.glob("*.incomplete"))
        if incomplete:
            issues.append(f"incomplete download artifact(s) present: {incomplete}")

    single_weights = model_dir / "model.safetensors"
    index_file = model_dir / "model.safetensors.index.json"
    total_weight_bytes = 0

    if single_weights.is_file():
        issues.extend(validate_safetensors_file(single_weights))
        total_weight_bytes += single_weights.stat().st_size
    elif index_file.is_file():
        try:
            index_data = json.loads(index_file.read_text(encoding="utf-8"))
            shards = sorted(set(index_data.get("weight_map", {}).values()))
            if not shards:
                issues.append("model.safetensors.index.json has empty weight_map")
            for shard in shards:
                shard_path = model_dir / shard
                issues.extend(validate_safetensors_file(shard_path))
                if shard_path.is_file():
                    total_weight_bytes += shard_path.stat().st_size
        except Exception as exc:
            issues.append(f"failed to parse model.safetensors.index.json: {exc}")
    else:
        issues.append("missing model weights (neither model.safetensors nor model.safetensors.index.json found)")

    if total_weight_bytes > 0 and min_total_bytes > 0 and total_weight_bytes < min_total_bytes:
        issues.append(
            f"total weight size too small: {total_weight_bytes:,} bytes (< {min_total_bytes:,} expected)"
        )

    return len(issues) == 0, issues


def select_precision(cfg_bf16: bool, cfg_fp16: bool, bf16_supported: bool) -> tuple[bool, bool]:
    """Explicit precision selection without ignoring fp16: false."""
    use_bf16 = bool(cfg_bf16) and bool(bf16_supported)
    use_fp16 = (not use_bf16) and bool(cfg_fp16)
    return use_bf16, use_fp16


def compute_warmup_steps(total_steps: int, warmup_ratio: float, explicit_warmup_steps: int | None = None) -> int:
    if explicit_warmup_steps is not None:
        return max(0, int(explicit_warmup_steps))
    if total_steps <= 0 or warmup_ratio <= 0:
        return 0
    return max(1, int(math.ceil(total_steps * float(warmup_ratio))))


def make_run_dir(outputs_root: Path, name_prefix: str, run_name: str | None = None) -> Path:
    """Create a unique, non-overwriting run directory."""
    if run_name:
        run_dir = outputs_root / run_name
        if run_dir.exists():
            raise FileExistsError(f"Run directory already exists (refusing to overwrite): {run_dir}")
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = outputs_root / f"{name_prefix}_{ts}"
        suffix = 1
        while run_dir.exists():
            run_dir = outputs_root / f"{name_prefix}_{ts}_{suffix}"
            suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def collect_package_versions() -> dict[str, str]:
    pkgs = (
        "torch",
        "triton",
        "transformers",
        "datasets",
        "accelerate",
        "peft",
        "bitsandbytes",
        "trl",
        "unsloth",
        "unsloth_zoo",
        "pyarrow",
        "yaml",
    )
    out: dict[str, str] = {}
    for name in pkgs:
        try:
            mod = importlib.import_module(name)
            out[name] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            out[name] = "NOT_INSTALLED"
    return out


REQUIRED_TRAINING_PACKAGES = (
    "torch",
    "triton",
    "transformers",
    "datasets",
    "accelerate",
    "peft",
    "bitsandbytes",
    "unsloth",
    "unsloth_zoo",
)


def probe_cuda_environment(torch_mod: Any | None = None, pkg_versions: dict[str, str] | None = None) -> dict[str, Any]:
    """Probe CUDA availability, compute capability, sm_120 support, Triton, and bitsandbytes versions."""
    if pkg_versions is None:
        pkg_versions = collect_package_versions()
    if torch_mod is None:
        try:
            torch_mod = importlib.import_module("torch")
        except Exception:
            torch_mod = None

    info: dict[str, Any] = {
        "cuda_available": False,
        "gpu_name": None,
        "cuda_version": None,
        "compute_capability": None,
        "arch_list": [],
        "sm_120_supported": False,
        "total_vram_gb": None,
        "bf16_supported": False,
        "torch_version": pkg_versions.get("torch", "NOT_INSTALLED"),
        "triton_version": pkg_versions.get("triton", "NOT_INSTALLED"),
        "bitsandbytes_version": pkg_versions.get("bitsandbytes", "NOT_INSTALLED"),
    }
    if torch_mod is None:
        return info

    info["cuda_version"] = getattr(torch_mod.version, "cuda", None)
    try:
        info["arch_list"] = list(torch_mod.cuda.get_arch_list())
    except Exception:
        info["arch_list"] = []
    info["sm_120_supported"] = "sm_120" in info["arch_list"]

    cuda_avail = bool(torch_mod.cuda.is_available())
    info["cuda_available"] = cuda_avail
    if cuda_avail:
        props = torch_mod.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["compute_capability"] = f"{props.major}.{props.minor}"
        info["total_vram_gb"] = round(props.total_memory / 1e9, 2)
        info["bf16_supported"] = bool(torch_mod.cuda.is_bf16_supported())
    return info


def persist_run_artifacts(
    run_dir: Path,
    status: str,
    peak_mem: dict[str, Any] | None = None,
    log_history: list[dict[str, Any]] | None = None,
    train_metrics: dict[str, Any] | None = None,
    best_model_checkpoint: str | None = None,
    best_metric: Any | None = None,
    error: BaseException | None = None,
) -> None:
    """Persist training logs, peak VRAM, eval summary, and explicit run status.

    Never marks an incomplete/failed run as completed.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    if peak_mem is not None:
        (run_dir / "peak_memory_stats.json").write_text(json.dumps(peak_mem, indent=2), encoding="utf-8")
    if log_history is not None:
        (run_dir / "trainer_log_history.json").write_text(json.dumps(log_history, indent=2), encoding="utf-8")
        eval_summary = {
            "best_model_checkpoint": best_model_checkpoint,
            "best_metric": best_metric,
            "eval_entries": [e for e in log_history if isinstance(e, dict) and "eval_loss" in e],
        }
        (run_dir / "eval_summary.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    if train_metrics is not None:
        (run_dir / "train_metrics.json").write_text(json.dumps(train_metrics, indent=2), encoding="utf-8")

    status_payload: dict[str, Any] = {
        "status": status,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if error is not None:
        status_payload["error_type"] = type(error).__name__
        status_payload["error_message"] = str(error)
    (run_dir / "run_status.json").write_text(json.dumps(status_payload, indent=2), encoding="utf-8")


@dataclass
class CompletionOnlyDataCollator:
    """Pads pre-tokenized (input_ids, labels) batches with -100 label masking.

    Prompt tokens and right-padding tokens are masked to -100, while the real trailing
    <|endoftext|> token in the response stays unmasked even when pad_token_id == eos_token_id.
    """

    pad_token_id: int
    pad_to_multiple_of: int = 8

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            max_len = ((max_len + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for f in features:
            ids = list(f["input_ids"])
            lbls = list(f["labels"])
            pad_len = max_len - len(ids)
            batch_input_ids.append(ids + [self.pad_token_id] * pad_len)
            batch_attention_mask.append([1] * len(ids) + [0] * pad_len)
            batch_labels.append(lbls + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def tokenize_and_filter_completion_only(
    examples: dict[str, list[str]],
    tokenizer: Any,
    prompt_col: str,
    response_col: str,
    max_seq_length: int,
    completion_only_loss: bool = True,
    drop_overlength: bool = True,
) -> dict[str, list[Any]]:
    """Tokenize prompt/response with completion-only loss masking.

    When drop_overlength=True (default), examples exceeding max_seq_length are dropped
    so final answers and EOS tokens are NEVER silently truncated.
    """
    eos_id = tokenizer.eos_token_id
    input_ids_out: list[list[int]] = []
    labels_out: list[list[int]] = []
    lengths_out: list[int] = []
    dropped_overlength = 0

    for prompt, response in zip(examples[prompt_col], examples[response_col]):
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        resp_ids = tokenizer(response, add_special_tokens=False)["input_ids"]

        if not resp_ids or (eos_id is not None and resp_ids[-1] != eos_id):
            raise ValueError(
                f"Response does not end with expected eos_token_id={eos_id}; "
                f"got tail={resp_ids[-3:] if resp_ids else resp_ids}"
            )

        ids = prompt_ids + resp_ids
        if len(ids) > max_seq_length:
            if drop_overlength:
                dropped_overlength += 1
                continue
            ids = ids[:max_seq_length]
            labels = ([-100] * len(prompt_ids) + resp_ids)[:max_seq_length]
        else:
            labels = ([-100] * len(prompt_ids) + resp_ids) if completion_only_loss else list(ids)

        if any(lbl != -100 for lbl in labels):
            input_ids_out.append(ids)
            labels_out.append(labels)
            lengths_out.append(len(ids))

    # Note: datasets.map expects equal lengths across returned columns, so track overlength in caller if needed.
    return {"input_ids": input_ids_out, "labels": labels_out, "length": lengths_out}


def verify_dry_run(cfg: dict[str, Any]) -> int:
    import pyarrow.parquet as pq

    model_path = Path(cfg["model"]["name_or_path"])
    data_cfg = cfg["data"]
    tr_cfg = cfg["training"]
    print("=== DRY RUN: CONFIGURATION & INTEGRITY CHECK ===")
    print("Model path:", model_path)
    print("max_seq_length:", cfg["model"]["max_seq_length"])
    print("drop_overlength:", data_cfg.get("drop_overlength", True))
    print("load_in_4bit:", cfg["model"]["load_in_4bit"])
    print("LoRA:", json.dumps(cfg["lora"], indent=2))
    print("Training:", json.dumps(tr_cfg, indent=2))

    # Model completeness validation
    ok_model, model_issues = validate_local_model_dir(model_path)
    print("\n=== MODEL COMPLETENESS CHECK ===")
    if ok_model:
        print("  PASS: All required files, safetensors headers, and weight sizes are valid.")
    else:
        print("  INCOMPLETE/INVALID:")
        for iss in model_issues:
            print(f"    - {iss}")

    # Data check
    print("\n=== DATA CHECK ===")
    ok_data = True
    for key in ("train_file", "val_file", "test_file"):
        p = Path(data_cfg[key])
        if not p.exists():
            print(f"  MISSING {key}: {p}")
            ok_data = False
            continue
        pf = pq.ParquetFile(p)
        cols = pf.schema_arrow.names
        missing_cols = [c for c in (data_cfg["prompt_column"], data_cfg["response_column"], "answer_type") if c not in cols]
        if missing_cols:
            print(f"  INVALID {key}: {p.name} missing cols {missing_cols}")
            ok_data = False
            continue
        print(f"  PASS {key:10s}: {p.name:20s} | {pf.metadata.num_rows:7,d} rows | cols={cols}")

    # Package & CUDA/sm_120 check (fail dry-run if required training packages or sm_120 are missing)
    print("\n=== PACKAGE VERSIONS ===")
    vers = collect_package_versions()
    for k, v in vers.items():
        print(f"  {k:14s}: {v}")
    missing_pkgs = [p for p in REQUIRED_TRAINING_PACKAGES if vers.get(p) == "NOT_INSTALLED"]
    ok_pkgs = len(missing_pkgs) == 0
    if not ok_pkgs:
        print(f"  MISSING REQUIRED TRAINING PACKAGES: {missing_pkgs}")

    print("\n=== CUDA & ARCHITECTURE CHECK ===")
    cuda_info = probe_cuda_environment(pkg_versions=vers)
    for key in (
        "cuda_available",
        "gpu_name",
        "cuda_version",
        "compute_capability",
        "sm_120_supported",
        "triton_version",
        "bitsandbytes_version",
    ):
        print(f"  {key:20s}: {cuda_info[key]}")
    print(f"  {'arch_list':20s}: {cuda_info['arch_list']}")

    ok_cuda = bool(cuda_info["cuda_available"])
    if ok_cuda and cuda_info["compute_capability"] == "12.0" and not cuda_info["sm_120_supported"]:
        ok_cuda = False
        print("  ERROR: GPU is sm_120 (compute capability 12.0) but 'sm_120' is missing from PyTorch arch_list.")

    if ok_model and ok_data and ok_pkgs and ok_cuda:
        print("\nDry run PASSED (model + data + packages + CUDA/sm_120 verified).")
        return 0
    print("\nDry run FAILED validation (see issues above).")
    return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train-file", type=str, default=None, help="Override config data.train_file")
    parser.add_argument("--val-file", type=str, default=None, help="Override config data.val_file")
    parser.add_argument("--max-steps", type=int, default=None, help="Override config training.max_steps")
    parser.add_argument("--run-name", type=str, default=None, help="Explicit non-existing run directory name")
    parser.add_argument("--dry-run", action="store_true", help="Validate config, model weights, and data only")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.train_file:
        cfg["data"]["train_file"] = args.train_file
    if args.val_file:
        cfg["data"]["val_file"] = args.val_file
    if args.max_steps is not None:
        cfg["training"]["max_steps"] = args.max_steps

    if args.dry_run:
        raise SystemExit(verify_dry_run(cfg))

    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    data_cfg = cfg["data"]
    tr_cfg = cfg["training"]
    save_cfg = cfg["saving"]
    run_cfg = cfg.get("run", {})

    # Fail fast if local model directory is incomplete or corrupt (NO silent HF fallback!)
    model_path = Path(model_cfg["name_or_path"])
    ok_model, model_issues = validate_local_model_dir(model_path)
    if not ok_model:
        raise RuntimeError(
            f"Local model validation failed for {model_path}:\n  - " + "\n  - ".join(model_issues)
        )

    # IMPORTANT: Import Unsloth FIRST before transformers / datasets / peft / torch
    # so Unsloth can monkey-patch kernels and Trainer internals cleanly.
    from unsloth import FastLanguageModel, is_bfloat16_supported
    import torch
    from datasets import load_dataset
    from transformers import Trainer, TrainingArguments

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available; QLoRA training requires a CUDA-capable GPU.")

    run_dir = make_run_dir(
        Path(run_cfg.get("outputs_root", PROJECT_DIR / "outputs" / "runs")),
        run_cfg.get("name_prefix", "qlora"),
        args.run_name,
    )
    print(f"Run output directory: {run_dir}")

    max_seq_length = int(model_cfg["max_seq_length"])
    print(f"Loading base model in 4-bit via Unsloth: {model_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(model_path),
        max_seq_length=max_seq_length,
        dtype=model_cfg.get("dtype"),
        load_in_4bit=bool(model_cfg.get("load_in_4bit", True)),
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )

    expected_eos = data_cfg.get("eos_token", "<|endoftext|>")
    if tokenizer.eos_token != expected_eos:
        raise ValueError(f"Expected eos_token={expected_eos!r}, got {tokenizer.eos_token!r}")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(
        f"Tokenizer ready | eos={tokenizer.eos_token!r} (id={tokenizer.eos_token_id}) "
        f"| pad={tokenizer.pad_token!r} (id={tokenizer.pad_token_id})"
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=int(lora_cfg["r"]),
        target_modules=list(lora_cfg["target_modules"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        bias=lora_cfg["bias"],
        use_gradient_checkpointing=lora_cfg["use_gradient_checkpointing"],
        random_state=int(lora_cfg.get("random_state", 42)),
        use_rslora=bool(lora_cfg.get("use_rslora", False)),
        loftq_config=lora_cfg.get("loftq_config"),
    )
    model.print_trainable_parameters()

    train_path = Path(data_cfg["train_file"])
    val_path = Path(data_cfg["val_file"])
    ds = load_dataset("parquet", data_files={"train": str(train_path), "validation": str(val_path)})
    raw_counts = {"train": len(ds["train"]), "validation": len(ds["validation"])}

    fn_kwargs = {
        "tokenizer": tokenizer,
        "prompt_col": data_cfg["prompt_column"],
        "response_col": data_cfg["response_column"],
        "max_seq_length": max_seq_length,
        "completion_only_loss": bool(data_cfg.get("completion_only_loss", True)),
        "drop_overlength": bool(data_cfg.get("drop_overlength", True)),
    }
    tokenized = ds.map(
        tokenize_and_filter_completion_only,
        fn_kwargs=fn_kwargs,
        batched=True,
        remove_columns=ds["train"].column_names,
        desc="Tokenizing (completion-only loss, drop overlength)",
    )
    kept_counts = {"train": len(tokenized["train"]), "validation": len(tokenized["validation"])}
    dropped_overlength = {
        "train": raw_counts["train"] - kept_counts["train"],
        "validation": raw_counts["validation"] - kept_counts["validation"],
    }
    print(
        f"Tokenized train={kept_counts['train']:,} (dropped overlength={dropped_overlength['train']:,}), "
        f"val={kept_counts['validation']:,} (dropped overlength={dropped_overlength['validation']:,})"
    )

    use_bf16, use_fp16 = select_precision(
        bool(tr_cfg.get("bf16", True)),
        bool(tr_cfg.get("fp16", False)),
        bool(is_bfloat16_supported()),
    )
    if not use_bf16 and not use_fp16:
        print("WARNING: Neither bf16 nor fp16 enabled; training will run in fp32.")

    eff_batch = int(tr_cfg["per_device_train_batch_size"]) * int(tr_cfg["gradient_accumulation_steps"])
    steps_per_epoch = max(1, math.ceil(kept_counts["train"] / eff_batch))
    planned_steps = int(tr_cfg["max_steps"]) if int(tr_cfg["max_steps"]) > 0 else int(steps_per_epoch * tr_cfg["num_train_epochs"])
    warmup_steps = compute_warmup_steps(
        planned_steps,
        float(tr_cfg.get("warmup_ratio", 0.05)),
        tr_cfg.get("warmup_steps"),
    )

    # Persist resolved config & run manifest BEFORE training begins
    resolved_cfg_path = run_dir / "resolved_config.yaml"
    resolved_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    manifest = {
        "run_dir": str(run_dir),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "path": str(model_path),
            "weights_bytes": (model_path / "model.safetensors").stat().st_size if (model_path / "model.safetensors").is_file() else None,
        },
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
            "bf16_supported": bool(is_bfloat16_supported()),
        },
        "precision": {"bf16": use_bf16, "fp16": use_fp16},
        "packages": collect_package_versions(),
        "dataset": {
            "train_file": str(train_path),
            "train_sha256": file_sha256(train_path),
            "val_file": str(val_path),
            "val_sha256": file_sha256(val_path),
            "raw_counts": raw_counts,
            "kept_counts": kept_counts,
            "dropped_overlength": dropped_overlength,
            "max_seq_length": max_seq_length,
            "drop_overlength": bool(data_cfg.get("drop_overlength", True)),
        },
        "schedule": {
            "effective_batch_size": eff_batch,
            "planned_steps": planned_steps,
            "warmup_steps": warmup_steps,
        },
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    import inspect

    ta_kwargs: dict[str, Any] = {
        "output_dir": str(run_dir / "checkpoints"),
        "num_train_epochs": tr_cfg["num_train_epochs"],
        "max_steps": int(tr_cfg["max_steps"]),
        "per_device_train_batch_size": int(tr_cfg["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(tr_cfg["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": int(tr_cfg["gradient_accumulation_steps"]),
        "learning_rate": float(tr_cfg["learning_rate"]),
        "lr_scheduler_type": tr_cfg["lr_scheduler_type"],
        "warmup_steps": warmup_steps,
        "weight_decay": float(tr_cfg["weight_decay"]),
        "max_grad_norm": float(tr_cfg["max_grad_norm"]),
        "optim": tr_cfg["optim"],
        "bf16": use_bf16,
        "fp16": use_fp16,
        "length_column_name": "length",
        "logging_steps": int(tr_cfg["logging_steps"]),
        "eval_strategy": tr_cfg["eval_strategy"],
        "eval_steps": int(tr_cfg["eval_steps"]),
        "save_strategy": tr_cfg["save_strategy"],
        "save_steps": int(tr_cfg["save_steps"]),
        "save_total_limit": int(tr_cfg["save_total_limit"]),
        "load_best_model_at_end": bool(tr_cfg["load_best_model_at_end"]),
        "metric_for_best_model": tr_cfg["metric_for_best_model"],
        "greater_is_better": bool(tr_cfg["greater_is_better"]),
        "seed": int(tr_cfg["seed"]),
        "report_to": tr_cfg["report_to"],
        "dataloader_num_workers": int(tr_cfg.get("dataloader_num_workers", 2)),
    }
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "group_by_length" in ta_params:
        ta_kwargs["group_by_length"] = bool(tr_cfg.get("group_by_length", False))
    elif bool(tr_cfg.get("group_by_length", False)):
        print("WARNING: Installed transformers version removed group_by_length from TrainingArguments; ignoring it.")
    training_args = TrainingArguments(**ta_kwargs)

    collator = CompletionOnlyDataCollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=collator,
    )

    torch.cuda.reset_peak_memory_stats()
    persist_run_artifacts(run_dir, status="running")
    print(
        f"Starting Unsloth QLoRA training | precision={'bf16' if use_bf16 else ('fp16' if use_fp16 else 'fp32')} "
        f"| eff_batch={eff_batch} | warmup_steps={warmup_steps}"
    )

    trainer_stats = None
    run_error: BaseException | None = None
    peak_mem: dict[str, Any] = {}
    try:
        trainer_stats = trainer.train()
    except BaseException as exc:
        run_error = exc
        raise
    finally:
        try:
            peak_mem = {
                "max_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
                "max_memory_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
            }
        except Exception:
            peak_mem = {}
        try:
            log_hist = list(getattr(trainer.state, "log_history", []))
            persist_run_artifacts(
                run_dir=run_dir,
                status="failed" if run_error is not None else "training_finished_saving",
                peak_mem=peak_mem or None,
                log_history=log_hist,
                train_metrics=trainer_stats.metrics if trainer_stats is not None else None,
                best_model_checkpoint=getattr(trainer.state, "best_model_checkpoint", None),
                best_metric=getattr(trainer.state, "best_metric", None),
                error=run_error,
            )
        except Exception as persist_exc:
            print(f"WARNING: failed to persist artifacts in finally block: {persist_exc}")

    try:
        if save_cfg.get("save_lora_adapter", True):
            adapter_dir = run_dir / "final_adapter"
            model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))
            print(f"Saved LoRA adapter to {adapter_dir}")

        if save_cfg.get("save_merged_16bit", False):
            merged_dir = run_dir / "merged_16bit"
            model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
            print(f"Saved merged 16-bit model to {merged_dir}")
    except BaseException as save_exc:
        persist_run_artifacts(run_dir=run_dir, status="failed", error=save_exc)
        raise

    persist_run_artifacts(run_dir=run_dir, status="completed")
    print(f"Completed. Peak VRAM allocated={peak_mem.get('max_memory_allocated_gb')} GB | reserved={peak_mem.get('max_memory_reserved_gb')} GB")


if __name__ == "__main__":
    main()
