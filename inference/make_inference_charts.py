#!/usr/bin/env python3
"""Generate individual PNG charts for inference runtime and precision retention benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_DIR / "outputs" / "charts"

BG, PANEL, GRID, FG, MUTED = "#0f1117", "#161b22", "#2d333b", "#e6edf3", "#8b949e"
COLORS = {
    "bf16_merged": "#3b82f6",
    "nf4_merged": "#10b981",
    "nf4_lora": "#f59e0b",
    "int8_merged": "#ef4444",
}
LABELS = {
    "bf16_merged": "bf16 merged",
    "nf4_merged": "NF4 merged (4-bit)",
    "nf4_lora": "NF4 + LoRA (unmerged)",
    "int8_merged": "INT8 merged (LLM.int8)",
}


def _setup() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID,
        "axes.labelcolor": FG, "text.color": FG, "xtick.color": FG, "ytick.color": MUTED,
        "grid.color": GRID, "grid.linestyle": "--", "grid.alpha": 0.65,
        "legend.facecolor": PANEL, "legend.edgecolor": GRID,
        "font.size": 10, "axes.titlesize": 13, "axes.titleweight": "bold",
    })


def _save(fig, name: str, rect=(0, 0.03, 1, 0.96)) -> None:
    path = OUT_DIR / name
    fig.tight_layout(pad=1.2, rect=rect)
    fig.savefig(path, dpi=180, facecolor=BG)
    plt.close(fig)
    print(f"Saved {path}")


def chart_prefill(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.7))
    for r in data["results"]:
        v = r["variant"]
        xs = [p["prompt_len"] for p in r["prefill"]]
        ax1.plot(xs, [p["ttft_ms"] for p in r["prefill"]], marker="o", lw=2.2, color=COLORS[v], label=LABELS[v])
        ax2.plot(xs, [p["prefill_tok_per_sec"] for p in r["prefill"]], marker="o", lw=2.2, color=COLORS[v], label=LABELS[v])
    ax1.set_title("TTFT (Prefill Latency)")
    ax1.set_xlabel("Prompt Length (tokens)")
    ax1.set_ylabel("TTFT (ms, lower is faster)")
    ax1.grid(True)
    ax2.set_title("Prefill Throughput")
    ax2.set_xlabel("Prompt Length (tokens)")
    ax2.set_ylabel("Tokens / sec (higher is faster)")
    ax2.grid(True)
    ax1.legend(loc="upper left", fontsize=8, frameon=True)
    fig.suptitle("Prefill Scaling (batch=1, GRPO-200 on RTX 5050 8 GB)", fontsize=13, fontweight="bold", y=0.98)
    _save(fig, "08_inference_prefill_ttft.png", rect=(0, 0.02, 1, 0.94))


def chart_decode(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.8))
    for r in data["results"]:
        v = r["variant"]
        dec = [d for d in r["decode"] if not d.get("oom")]
        bs = [d["batch_size"] for d in dec]
        ax1.plot(bs, [d["total_tok_per_sec"] for d in dec], marker="o", lw=2.2, color=COLORS[v], label=LABELS[v])
        ax2.plot(bs, [d["tpot_ms"] for d in dec], marker="o", lw=2.2, color=COLORS[v], label=LABELS[v])
    ax1.set_title("Total Decode Throughput")
    ax1.set_xlabel("Batch Size")
    ax1.set_ylabel("Tokens / sec (higher is faster)")
    ax1.grid(True)
    ax2.set_title("Time Per Output Token (TPOT)")
    ax2.set_xlabel("Batch Size")
    ax2.set_ylabel("ms / token (lower is faster)")
    ax2.grid(True)
    ax1.legend(loc="upper left", fontsize=8, frameon=True)
    fig.suptitle("Decode Scaling: bf16 vs NF4 vs INT8 vs Unmerged LoRA (128 gen tokens)", fontsize=13, fontweight="bold", y=0.98)
    fig.text(0.5, 0.01, "NF4 merged wins at bs=1 (61.5 vs 44.5 tok/s, memory-bound). bf16 merged overtakes at bs=48 (1,640 vs 1,404 tok/s, compute-bound). Merging LoRA gives 2.45x speedup at bs=1.", ha="center", fontsize=8, color=MUTED)
    _save(fig, "09_inference_decode_throughput.png", rect=(0, 0.05, 1, 0.93))


def chart_kv(data: dict) -> None:
    res = data["results"]
    names = [LABELS[r["variant"]].replace(" (", "\n(") for r in res]
    kv_on = [r["kv_cache_ablation"]["kv_on"]["total_ms"] / 1000.0 for r in res]
    kv_off = [r["kv_cache_ablation"]["kv_off"]["total_ms"] / 1000.0 for r in res]
    sp = [r["kv_cache_ablation"]["speedup_x"] for r in res]
    x, w = np.arange(len(names)), 0.34
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    b_on = ax.bar(x - w / 2, kv_on, w, label="KV-cache ON", color="#10b981")
    b_off = ax.bar(x + w / 2, kv_off, w, label="KV-cache OFF", color="#ef4444")
    for b in list(b_on) + list(b_off):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.25, f"{h:.1f}s", ha="center", fontsize=8.2, fontweight="bold")
    for i, s in enumerate(sp):
        ax.text(x[i], max(kv_on[i], kv_off[i]) + 1.15, f"{s:.2f}x faster", ha="center", fontsize=9, fontweight="bold", color="#f59e0b")
    ax.set_xticks(x, names)
    ax.set_ylim(0, max(kv_off) + 2.8)
    ax.set_ylabel("Generation Time (sec, lower is faster)")
    ax.set_title("KV-Cache ON vs OFF Ablation (prompt=256, gen=128, batch=1)", pad=12)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True)
    _save(fig, "10_inference_kv_cache.png")


def chart_pareto(data: dict) -> None:
    acc_files = {
        "bf16_merged": PROJECT_DIR / "outputs/benchmarks/inf_grpo200_bf16_math500/summary.json",
        "nf4_merged": PROJECT_DIR / "outputs/benchmarks/inf_grpo200_nf4_math500/summary.json",
        "nf4_lora": PROJECT_DIR / "outputs/benchmarks/ext_grpo200_math500/summary.json",
    }
    pts = []
    for r in data["results"]:
        v = r["variant"]
        p = acc_files.get(v)
        if not p or not p.is_file():
            continue
        js = json.loads(p.read_text(encoding="utf-8"))
        acc = js["sft"]["norm_accuracy_pct"] if "sft" in js else js["norm_accuracy_pct"]
        pts.append((v, r["weight_vram_gb"], r["decode"][0]["total_tok_per_sec"], acc, r["decode"][-1]["total_tok_per_sec"]))

    if not pts:
        print("Skipping 11_inference_pareto.png (no accuracy retention summaries yet).")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.7))
    for v, vram, tps1, acc, tps48 in pts:
        ax1.scatter(tps1, acc, s=vram * 120, color=COLORS[v], alpha=0.9, edgecolor=FG, linewidth=1.2)
        ax1.annotate(f"{LABELS[v]}\n({vram:.2f} GB, {acc:.1f}%)", xy=(tps1, acc), xytext=(8, 4), textcoords="offset points", fontsize=8.2, fontweight="bold")
        ax2.scatter(vram, acc, s=max(80, tps48 * 0.22), color=COLORS[v], alpha=0.9, edgecolor=FG, linewidth=1.2)
        ax2.annotate(f"{LABELS[v]}\n({tps48:.0f} tok/s @ bs48)", xy=(vram, acc), xytext=(8, -6), textcoords="offset points", fontsize=8.2, fontweight="bold")
    accs = [p[3] for p in pts]
    ylo, yhi = min(accs) - 2.5, max(accs) + 2.5
    ax1.set_ylim(ylo, yhi)
    ax1.set_xlim(15, 84)
    ax1.set_xlabel("bs=1 Decode Speed (tok/s, higher is better)")
    ax1.set_ylabel("MATH-500 Normalized Acc (%)")
    ax1.set_title("Speed vs Accuracy (bubble = VRAM)")
    ax1.grid(True)

    ax2.set_ylim(ylo, yhi)
    ax2.set_xlim(0.8, 4.35)
    ax2.set_xlabel("Weight VRAM (GB, lower is better)")
    ax2.set_ylabel("MATH-500 Normalized Acc (%)")
    ax2.set_title("VRAM vs Accuracy (bubble = bs=48 tok/s)")
    ax2.grid(True)
    fig.suptitle("GRPO-200 Precision Tradeoff: Accuracy Retention vs Memory & Speed", fontsize=13, fontweight="bold", y=0.98)
    _save(fig, "11_inference_pareto.png", rect=(0, 0.02, 1, 0.94))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _setup()
    data = json.loads((PROJECT_DIR / "outputs/inference/runtime_bench.json").read_text(encoding="utf-8"))
    chart_prefill(data)
    chart_decode(data)
    chart_kv(data)
    chart_pareto(data)


if __name__ == "__main__":
    main()
