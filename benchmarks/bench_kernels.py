#!/usr/bin/env python3
"""Micro-benchmarks for all fastsft Triton kernels vs PyTorch eager (and Unsloth where available)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from fastsft.kernels import (
    fast_cross_entropy,
    fast_linear_cross_entropy,
    fast_rmsnorm,
    fast_rope,
    fast_swiglu,
)

OUT_DIR = Path(__file__).resolve().parent / "results"


def _cuda_time_ms(fn, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _peak_mb(fn) -> float:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def bench_rmsnorm() -> list[dict]:
    results = []
    for B, S, D in [(4, 512, 1536), (4, 1024, 2048), (4, 1024, 4096)]:
        x = torch.randn((B, S, D), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.ones((D,), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)

        def eager():
            y = fast_rmsnorm(x, w, use_triton=False)
            y.backward(dy)
            x.grad = None; w.grad = None

        def triton_fn():
            y = fast_rmsnorm(x, w, use_triton=True)
            y.backward(dy)
            x.grad = None; w.grad = None

        t_e = _cuda_time_ms(eager)
        t_t = _cuda_time_ms(triton_fn)
        m_e = _peak_mb(eager)
        m_t = _peak_mb(triton_fn)
        results.append({
            "shape": f"{B}x{S}x{D}",
            "eager_ms": round(t_e, 3),
            "triton_ms": round(t_t, 3),
            "speedup_x": round(t_e / t_t, 2),
            "eager_mb": round(m_e, 1),
            "triton_mb": round(m_t, 1),
            "vram_saved_pct": round(100.0 * (m_e - m_t) / max(m_e, 1e-6), 1),
        })
    return results


def bench_swiglu() -> list[dict]:
    results = []
    for B, S, I in [(4, 512, 4096), (4, 1024, 8960)]:
        g = torch.randn((B, S, I), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        u = torch.randn((B, S, I), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(g)

        def run(mode: str, use_triton: bool):
            def _fn():
                y = fast_swiglu(g, u, mode=mode, use_triton=use_triton)
                y.backward(dy)
                g.grad = None; u.grad = None
            return _fn

        fn_e = run("eager", False)
        fn_r = run("fused_recompute", True)
        fn_c = run("fused_cache", True)

        t_e, m_e = _cuda_time_ms(fn_e), _peak_mb(fn_e)
        t_r, m_r = _cuda_time_ms(fn_r), _peak_mb(fn_r)
        t_c, m_c = _cuda_time_ms(fn_c), _peak_mb(fn_c)
        results.append({
            "shape": f"{B}x{S}x{I}",
            "eager_ms": round(t_e, 3),
            "cache_ms": round(t_c, 3),
            "recompute_ms": round(t_r, 3),
            "speedup_cache_x": round(t_e / t_c, 2),
            "speedup_recompute_x": round(t_e / t_r, 2),
            "eager_mb": round(m_e, 1),
            "cache_mb": round(m_c, 1),
            "recompute_mb": round(m_r, 1),
        })
    return results


def bench_rope() -> list[dict]:
    results = []
    for B, HQ, HK, S, D in [(4, 12, 2, 1024, 128), (4, 32, 8, 512, 128)]:
        q = torch.randn((B, HQ, S, D), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn((B, HK, S, D), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        cos = torch.randn((S, D // 2), device="cuda", dtype=torch.bfloat16)
        sin = torch.randn((S, D // 2), device="cuda", dtype=torch.bfloat16)
        dq = torch.randn_like(q)
        dk = torch.randn_like(k)

        def eager():
            qr, kr = fast_rope(q, k, cos, sin, inplace=False, use_triton=False)
            (qr * dq).sum().add((kr * dk).sum()).backward()
            q.grad = None; k.grad = None

        def triton_fn():
            qr, kr = fast_rope(q, k, cos, sin, inplace=False, use_triton=True)
            (qr * dq).sum().add((kr * dk).sum()).backward()
            q.grad = None; k.grad = None

        t_e, m_e = _cuda_time_ms(eager), _peak_mb(eager)
        t_t, m_t = _cuda_time_ms(triton_fn), _peak_mb(triton_fn)
        results.append({
            "shape": f"{B}x({HQ}/{HK})x{S}x{D}",
            "eager_ms": round(t_e, 3),
            "triton_ms": round(t_t, 3),
            "speedup_x": round(t_e / t_t, 2),
            "eager_mb": round(m_e, 1),
            "triton_mb": round(m_t, 1),
        })
    return results


def bench_linear_ce() -> list[dict]:
    results = []
    # Representative vocab sizes (Llama 32k, Qwen2.5 152k)
    for N, D, V, chunk in [(1024, 1536, 32000, 256), (1024, 1536, 151936, 256), (2048, 1536, 151936, 256)]:
        h = torch.randn((N, D), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn((V, D), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        t = torch.randint(0, V, (N,), device="cuda")

        def eager():
            logits = (h @ w.t()).float()
            loss = F.cross_entropy(logits, t, ignore_index=-100)
            loss.backward()
            h.grad = None; w.grad = None

        def chunked_recompute():
            loss = fast_linear_cross_entropy(h, w, t, chunk_size=chunk, recompute_logits=True, use_triton=True)
            loss.backward()
            h.grad = None; w.grad = None

        def chunked_fast():
            loss = fast_linear_cross_entropy(h, w, t, chunk_size=chunk, recompute_logits=False, use_triton=True)
            loss.backward()
            h.grad = None; w.grad = None

        row = {"shape": f"N={N},D={D},V={V},c={chunk}"}
        for label, fn in [("eager", eager), ("chunked_recomp", chunked_recompute), ("chunked_fast", chunked_fast)]:
            try:
                m = _peak_mb(fn)
                ms = _cuda_time_ms(fn, warmup=3, iters=10)
                row[f"{label}_ms"] = round(ms, 2)
                row[f"{label}_mb"] = round(m, 1)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                row[f"{label}_ms"] = "OOM"
                row[f"{label}_mb"] = "OOM"
        results.append(row)
    return results


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    print(f"Benchmarking fastsft Triton kernels on {gpu}...")
    data = {
        "gpu": gpu,
        "torch": torch.__version__,
        "rmsnorm": bench_rmsnorm(),
        "swiglu": bench_swiglu(),
        "rope": bench_rope(),
        "linear_ce": bench_linear_ce(),
    }
    out = OUT_DIR / "kernel_bench.json"
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data, indent=2))
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
