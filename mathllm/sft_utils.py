"""Shared SFT helpers: config, model validation, tokenization, collator, and artifact logging."""

from __future__ import annotations

import importlib
import json
import math
import struct
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REQUIRED_MODEL_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json")
REQUIRED_PACKAGES = ("torch", "triton", "transformers", "datasets", "accelerate", "peft", "bitsandbytes", "unsloth", "unsloth_zoo")
TRACKED_PACKAGES = REQUIRED_PACKAGES + ("trl", "pyarrow", "yaml")


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def validate_safetensors_file(path: Path) -> list[str]:
    if not path.exists():
        return [f"missing weight file: {path.name}"]
    size = path.stat().st_size
    if size < 16:
        return [f"corrupt/truncated safetensors (size={size}): {path.name}"]
    try:
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            if hlen == 0 or 8 + hlen > size:
                return [f"invalid safetensors header_len={hlen}: {path.name}"]
            header = json.loads(f.read(hlen).decode("utf-8"))
        tensors = [v for k, v in header.items() if k != "__metadata__"]
        if not tensors:
            return [f"safetensors contains zero tensors: {path.name}"]
        max_end = max(v["data_offsets"][1] for v in tensors)
        return [] if size == 8 + hlen + max_end else [f"safetensors size mismatch: {path.name}"]
    except Exception as exc:
        return [f"failed to parse safetensors header in {path.name}: {exc}"]


def validate_local_model_dir(model_dir: Path, min_total_bytes: int = 2_500_000_000) -> tuple[bool, list[str]]:
    if not model_dir.is_dir():
        return False, [f"model directory does not exist: {model_dir}"]
    issues = [f"missing required file: {f}" for f in REQUIRED_MODEL_FILES if not (model_dir / f).is_file()]
    dl_cache = model_dir / ".cache" / "huggingface" / "download"
    if dl_cache.exists() and (inc := sorted(p.name for p in dl_cache.glob("*.incomplete"))):
        issues.append(f"incomplete download artifact(s) present: {inc}")

    single, index = model_dir / "model.safetensors", model_dir / "model.safetensors.index.json"
    total_bytes = 0
    if single.is_file():
        issues.extend(validate_safetensors_file(single))
        total_bytes += single.stat().st_size
    elif index.is_file():
        shards = sorted(set(json.loads(index.read_text()).get("weight_map", {}).values()))
        if not shards:
            issues.append("model.safetensors.index.json has empty weight_map")
        for s in shards:
            issues.extend(validate_safetensors_file(model_dir / s))
            total_bytes += (model_dir / s).stat().st_size if (model_dir / s).is_file() else 0
    else:
        issues.append("missing model weights (no model.safetensors or index)")
    if 0 < total_bytes < min_total_bytes:
        issues.append(f"total weight size too small: {total_bytes:,} < {min_total_bytes:,}")
    return len(issues) == 0, issues


def select_precision(cfg_bf16: bool, cfg_fp16: bool, bf16_supported: bool) -> tuple[bool, bool]:
    use_bf16 = bool(cfg_bf16) and bool(bf16_supported)
    return use_bf16, (not use_bf16) and bool(cfg_fp16)


def compute_warmup_steps(total_steps: int, warmup_ratio: float, explicit: int | None = None) -> int:
    if explicit is not None:
        return max(0, int(explicit))
    return max(1, math.ceil(total_steps * float(warmup_ratio))) if total_steps > 0 and warmup_ratio > 0 else 0


def make_run_dir(outputs_root: Path, name_prefix: str, run_name: str | None = None) -> Path:
    if run_name:
        run_dir = outputs_root / run_name
        if run_dir.exists():
            raise FileExistsError(f"Run directory already exists (refusing to overwrite): {run_dir}")
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir, suffix = outputs_root / f"{name_prefix}_{ts}", 1
        while run_dir.exists():
            run_dir, suffix = outputs_root / f"{name_prefix}_{ts}_{suffix}", suffix + 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def collect_package_versions() -> dict[str, str]:
    out = {}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = str(getattr(importlib.import_module(name), "__version__", "installed"))
        except Exception:
            out[name] = "NOT_INSTALLED"
    return out


def probe_cuda_environment(torch_mod: Any | None = None, pkg_versions: dict[str, str] | None = None) -> dict[str, Any]:
    vers = pkg_versions or collect_package_versions()
    if torch_mod is None:
        try:
            torch_mod = importlib.import_module("torch")
        except Exception:
            torch_mod = None
    info: dict[str, Any] = {
        "cuda_available": False, "gpu_name": None, "cuda_version": None, "compute_capability": None,
        "arch_list": [], "sm_120_supported": False, "total_vram_gb": None, "bf16_supported": False,
        "torch_version": vers.get("torch", "NOT_INSTALLED"), "triton_version": vers.get("triton", "NOT_INSTALLED"),
        "bitsandbytes_version": vers.get("bitsandbytes", "NOT_INSTALLED"),
    }
    if torch_mod is None:
        return info
    info["cuda_version"] = getattr(torch_mod.version, "cuda", None)
    info["arch_list"] = list(getattr(torch_mod.cuda, "get_arch_list", lambda: [])())
    info["sm_120_supported"] = "sm_120" in info["arch_list"]
    if torch_mod.cuda.is_available():
        props = torch_mod.cuda.get_device_properties(0)
        info.update({
            "cuda_available": True, "gpu_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "total_vram_gb": round(props.total_memory / 1e9, 2),
            "bf16_supported": bool(torch_mod.cuda.is_bf16_supported()),
        })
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
    run_dir.mkdir(parents=True, exist_ok=True)
    if peak_mem is not None:
        (run_dir / "peak_memory_stats.json").write_text(json.dumps(peak_mem, indent=2))
    if log_history is not None:
        (run_dir / "trainer_log_history.json").write_text(json.dumps(log_history, indent=2))
        eval_summary = {
            "best_model_checkpoint": best_model_checkpoint,
            "best_metric": best_metric,
            "eval_entries": [e for e in log_history if isinstance(e, dict) and "eval_loss" in e],
        }
        (run_dir / "eval_summary.json").write_text(json.dumps(eval_summary, indent=2))
    if train_metrics is not None:
        (run_dir / "train_metrics.json").write_text(json.dumps(train_metrics, indent=2))
    payload = {"status": status, "updated_at_utc": datetime.now(timezone.utc).isoformat()}
    if error is not None:
        payload.update({"error_type": type(error).__name__, "error_message": str(error)})
    (run_dir / "run_status.json").write_text(json.dumps(payload, indent=2))


@dataclass
class CompletionOnlyDataCollator:
    pad_token_id: int
    pad_to_multiple_of: int = 8

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            max_len = ((max_len + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of
        ids_b, mask_b, lbl_b = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            ids_b.append(list(f["input_ids"]) + [self.pad_token_id] * pad)
            mask_b.append([1] * len(f["input_ids"]) + [0] * pad)
            lbl_b.append(list(f["labels"]) + [-100] * pad)
        return {
            "input_ids": torch.tensor(ids_b, dtype=torch.long),
            "attention_mask": torch.tensor(mask_b, dtype=torch.long),
            "labels": torch.tensor(lbl_b, dtype=torch.long),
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
    eos_id = tokenizer.eos_token_id
    ids_out, lbls_out, lens_out = [], [], []
    for prompt, response in zip(examples[prompt_col], examples[response_col]):
        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        r_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
        if not r_ids or (eos_id is not None and r_ids[-1] != eos_id):
            raise ValueError(f"Response does not end with eos_token_id={eos_id}; got tail={r_ids[-3:]}")
        ids = p_ids + r_ids
        if len(ids) > max_seq_length:
            if drop_overlength:
                continue
            ids = ids[:max_seq_length]
            lbls = ([-100] * len(p_ids) + r_ids)[:max_seq_length]
        else:
            lbls = ([-100] * len(p_ids) + r_ids) if completion_only_loss else list(ids)
        if any(x != -100 for x in lbls):
            ids_out.append(ids)
            lbls_out.append(lbls)
            lens_out.append(len(ids))
    return {"input_ids": ids_out, "labels": lbls_out, "length": lens_out}
