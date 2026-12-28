#!/usr/bin/env python3
"""CUDA-synchronized inference runtime profiler: prefill/TTFT, decode throughput, KV-cache."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mathllm import PROJECT_DIR


def _load_variant(name: str, base_dir: Path, merged_dir: Path, adapter_dir: Path):
    kw: dict[str, Any] = {"device_map": {"": 0}, "low_cpu_mem_usage": True, "dtype": torch.bfloat16}
    src = base_dir if name == "nf4_lora" else merged_dir
    if name in ("nf4_merged", "nf4_lora"):
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif name == "int8_merged":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(str(src), **kw)
    except TypeError:
        kw["torch_dtype"] = kw.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(str(src), **kw)
    if name == "nf4_lora":
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model


def _cuda_ms(fn) -> float:
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end))


def _make_inputs(bs: int, seq_len: int, vocab_id: int = 100) -> dict[str, torch.Tensor]:
    ids = torch.full((bs, seq_len), vocab_id, dtype=torch.long, device="cuda")
    mask = torch.ones_like(ids)
    return {"input_ids": ids, "attention_mask": mask}


def bench_variant(
    name: str, base_dir: Path, merged_dir: Path, adapter_dir: Path,
    prefill_lens: list[int], batch_sizes: list[int], decode_tokens: int,
    kv_prompt_len: int, kv_decode_tokens: int,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    model = _load_variant(name, base_dir, merged_dir, adapter_dir)
    torch.cuda.synchronize()
    load_sec = round(time.perf_counter() - t_load, 2)
    weight_vram_gb = round(torch.cuda.memory_allocated() / 1e9, 3)

    # Warmup
    with torch.inference_mode():
        model.generate(**_make_inputs(1, 64), max_new_tokens=8, min_new_tokens=8, do_sample=False, use_cache=True)
    torch.cuda.synchronize()

    # 1. Prefill (TTFT) latency across prompt lengths (batch=1)
    prefill = []
    for plen in prefill_lens:
        inp = _make_inputs(1, plen)
        times = []
        with torch.inference_mode():
            for _ in range(3):
                times.append(_cuda_ms(lambda: model(**inp, use_cache=True)))
        med_ms = sorted(times)[1]
        prefill.append({"prompt_len": plen, "ttft_ms": round(med_ms, 2), "prefill_tok_per_sec": round(plen / (med_ms / 1000.0), 1)})

    # 2. Pure decode throughput across batch sizes (prompt=128, fixed decode_tokens)
    decode = []
    for bs in batch_sizes:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            inp = _make_inputs(bs, 128)
            with torch.inference_mode():
                # 1-token prefill baseline to subtract pure prefill
                pre_ms = _cuda_ms(lambda: model(**inp, use_cache=True))
                gen_ms = _cuda_ms(lambda: model.generate(
                    **inp, max_new_tokens=decode_tokens, min_new_tokens=decode_tokens,
                    do_sample=False, use_cache=True,
                ))
            dec_ms = max(1.0, gen_ms - pre_ms)
            total_toks = bs * decode_tokens
            decode.append({
                "batch_size": bs, "gen_ms": round(gen_ms, 1), "decode_ms": round(dec_ms, 1),
                "total_tok_per_sec": round(total_toks / (dec_ms / 1000.0), 1),
                "per_req_tok_per_sec": round(decode_tokens / (dec_ms / 1000.0), 1),
                "tpot_ms": round(dec_ms / decode_tokens, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            })
        except torch.cuda.OutOfMemoryError:
            decode.append({"batch_size": bs, "oom": True})
            torch.cuda.empty_cache()
            break

    # 3. KV-cache ON vs OFF ablation (batch=1, prompt=kv_prompt_len, gen=kv_decode_tokens)
    kv_ablation = {}
    inp_kv = _make_inputs(1, kv_prompt_len)
    for use_kv in (True, False):
        with torch.inference_mode():
            ms = _cuda_ms(lambda: model.generate(
                **inp_kv, max_new_tokens=kv_decode_tokens, min_new_tokens=kv_decode_tokens,
                do_sample=False, use_cache=use_kv,
            ))
        kv_ablation["kv_on" if use_kv else "kv_off"] = {
            "total_ms": round(ms, 1),
            "tok_per_sec": round(kv_decode_tokens / (ms / 1000.0), 1),
        }
    kv_ablation["speedup_x"] = round(kv_ablation["kv_off"]["total_ms"] / kv_ablation["kv_on"]["total_ms"], 2)

    result = {
        "variant": name, "load_sec": load_sec, "weight_vram_gb": weight_vram_gb,
        "prefill": prefill, "decode": decode, "kv_cache_ablation": kv_ablation,
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", type=Path, default=PROJECT_DIR / "models/Qwen2.5-1.5B")
    p.add_argument("--merged-model", type=Path, default=PROJECT_DIR / "outputs/merged/grpo200_bf16")
    p.add_argument("--adapter", type=Path, default=PROJECT_DIR / "outputs/runs/grpo_1ep_sft_250/checkpoints/checkpoint-200")
    p.add_argument("--variants", nargs="+", default=["bf16_merged", "int8_merged", "nf4_merged", "nf4_lora"])
    p.add_argument("--prefill-lens", type=int, nargs="+", default=[128, 512, 1024, 2048])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16, 32, 48])
    p.add_argument("--decode-tokens", type=int, default=128)
    p.add_argument("--output", type=Path, default=PROJECT_DIR / "outputs/inference/runtime_bench.json")
    args = p.parse_args()

    # Keep tokenizer loaded once to verify merged dir
    AutoTokenizer.from_pretrained(str(args.merged_model))
    props = torch.cuda.get_device_properties(0)
    payload: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": {"name": props.name, "total_vram_gb": round(props.total_memory / 1e9, 2)},
        "config": {
            "prefill_lens": args.prefill_lens, "batch_sizes": args.batch_sizes,
            "decode_tokens": args.decode_tokens, "kv_prompt_len": 256, "kv_decode_tokens": 128,
        },
        "results": [],
    }
    for v in args.variants:
        print(f"\n=== BENCHMARKING {v} ===", flush=True)
        res = bench_variant(v, args.base_model, args.merged_model, args.adapter,
                            args.prefill_lens, args.batch_sizes, args.decode_tokens, 256, 128)
        payload["results"].append(res)
        d1 = res["decode"][0]
        db = [d for d in res["decode"] if not d.get("oom")][-1]
        print(f"  load={res['load_sec']}s | weights={res['weight_vram_gb']} GB | "
              f"bs=1: {d1['total_tok_per_sec']} tok/s ({d1['tpot_ms']} ms/tok) | "
              f"bs={db['batch_size']}: {db['total_tok_per_sec']} tok/s ({db['peak_vram_gb']} GB) | "
              f"KV speedup={res['kv_cache_ablation']['speedup_x']}x", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved runtime benchmarks -> {args.output}")


if __name__ == "__main__":
    main()
