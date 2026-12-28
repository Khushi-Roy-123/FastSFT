#!/usr/bin/env python3
"""Generate simple, paper-style PNG charts for inference runtime and precision benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_DIR / "outputs" / "charts"

DARK, MUTED, GRID = "#222222", "#555555", "#e0e0e0"
COLORS = {
    "bf16_merged": "#3b6ea5",
    "nf4_merged": "#4e8c6f",
    "nf4_lora": "#c9853b",
    "int8_merged": "#b85450",
}
MARKERS = {
    "bf16_merged": "o",
    "nf4_merged": "s",
    "nf4_lora": "^",
    "int8_merged": "D",
}
LABELS = {
    "bf16_merged": "bf16 merged",
    "nf4_merged": "NF4 merged (4-bit)",
    "nf4_lora": "NF4 + LoRA (unmerged)",
    "int8_merged": "INT8 merged (LLM.int8)",
}


def _setup() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#bbbbbb",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": DARK,
        "text.color": DARK,
        "xtick.color": DARK,
        "ytick.color": MUTED,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "grid.color": GRID,
        "grid.linestyle": "-",
        "grid.linewidth": 0.7,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "normal",
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    })


def _save(fig, name: str, rect=(0, 0, 1, 0.93)) -> None:
    path = OUT_DIR / name
    fig.tight_layout(pad=1.2, rect=rect)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


def chart_prefill(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for r in data["results"]:
        v = r["variant"]
        xs = [p["prompt_len"] for p in r["prefill"]]
        ax1.plot(xs, [p["ttft_ms"] for p in r["prefill"]], marker=MARKERS[v], markersize=5, lw=1.8, color=COLORS[v], label=LABELS[v])
        ax2.plot(xs, [p["prefill_tok_per_sec"] for p in r["prefill"]], marker=MARKERS[v], markersize=5, lw=1.8, color=COLORS[v], label=LABELS[v])
    ax1.set_title("TTFT (Prefill Latency)", loc="left")
    ax1.set_xlabel("Prompt Length (tokens)")
    ax1.set_ylabel("TTFT (ms, lower is better)")
    ax1.grid(True)
    ax2.set_title("Prefill Throughput", loc="left")
    ax2.set_xlabel("Prompt Length (tokens)")
    ax2.set_ylabel("Tokens / sec (higher is better)")
    ax2.grid(True)
    ax1.legend(loc="upper left")
    fig.suptitle("Prefill Scaling (batch=1, GRPO-200 on RTX 5050 8 GB)", fontsize=12, fontweight="normal", y=0.98)
    _save(fig, "08_inference_prefill_ttft.png")


def chart_decode(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.3))
    for r in data["results"]:
        v = r["variant"]
        dec = [d for d in r["decode"] if not d.get("oom")]
        bs = [d["batch_size"] for d in dec]
        ax1.plot(bs, [d["total_tok_per_sec"] for d in dec], marker=MARKERS[v], markersize=5, lw=1.8, color=COLORS[v], label=LABELS[v])
        ax2.plot(bs, [d["tpot_ms"] for d in dec], marker=MARKERS[v], markersize=5, lw=1.8, color=COLORS[v], label=LABELS[v])
    ax1.set_title("Decode Throughput", loc="left")
    ax1.set_xlabel("Batch Size")
    ax1.set_ylabel("Tokens / sec (higher is better)")
    ax1.grid(True)
    ax2.set_title("Time Per Output Token (TPOT)", loc="left")
    ax2.set_xlabel("Batch Size")
    ax2.set_ylabel("ms / token (lower is better)")
    ax2.grid(True)
    ax1.legend(loc="upper left")
    fig.suptitle("Decode Scaling (128 generated tokens, GRPO-200)", fontsize=12, fontweight="normal", y=0.98)
    _save(fig, "09_inference_decode_throughput.png")


def chart_kv(data: dict) -> None:
    res = data["results"]
    names = [LABELS[r["variant"]].replace(" (", "\n(") for r in res]
    kv_on = [r["kv_cache_ablation"]["kv_on"]["total_ms"] / 1000.0 for r in res]
    kv_off = [r["kv_cache_ablation"]["kv_off"]["total_ms"] / 1000.0 for r in res]
    sp = [r["kv_cache_ablation"]["speedup_x"] for r in res]
    x, w = np.arange(len(names)), 0.34
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    b_on = ax.bar(x - w / 2, kv_on, w, label="KV-cache ON", color="#4e8c6f")
    b_off = ax.bar(x + w / 2, kv_off, w, label="KV-cache OFF", color="#b85450")
    for b in list(b_on) + list(b_off):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.25, f"{h:.1f}s", ha="center", fontsize=8, color=MUTED)
    for i, s in enumerate(sp):
        ax.text(x[i], max(kv_on[i], kv_off[i]) + 1.1, f"{s:.2f}x", ha="center", fontsize=8.5, color=DARK)
    ax.set_xticks(x, names)
    ax.set_ylim(0, max(kv_off) + 2.6)
    ax.set_ylabel("Generation Time (sec, lower is better)")
    ax.set_title("KV-Cache ON vs OFF (prompt=256, gen=128, batch=1)", pad=10, loc="left")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left")
    _save(fig, "10_inference_kv_cache.png", rect=(0, 0, 1, 1))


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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.2))
    for v, vram, tps1, acc, tps48 in pts:
        ax1.scatter(tps1, acc, s=65, marker=MARKERS[v], color=COLORS[v])
        ax1.annotate(f"{LABELS[v]}\n{acc:.1f}%, {vram:.2f} GB", xy=(tps1, acc), xytext=(7, 4), textcoords="offset points", fontsize=8, color=DARK)
        ax2.scatter(vram, acc, s=65, marker=MARKERS[v], color=COLORS[v])
        ax2.annotate(f"{LABELS[v]}\n{tps48:.0f} tok/s @ bs48", xy=(vram, acc), xytext=(7, -6), textcoords="offset points", fontsize=8, color=DARK)
    accs = [p[3] for p in pts]
    ylo, yhi = min(accs) - 2.2, max(accs) + 2.2
    ax1.set_ylim(ylo, yhi)
    ax1.set_xlim(18, 86)
    ax1.set_xlabel("bs=1 Decode Speed (tok/s)")
    ax1.set_ylabel("MATH-500 Normalized Acc (%)")
    ax1.set_title("Speed vs Accuracy", loc="left")
    ax1.grid(True)

    ax2.set_ylim(ylo, yhi)
    ax2.set_xlim(0.9, 4.4)
    ax2.set_xlabel("Weight VRAM (GB)")
    ax2.set_ylabel("MATH-500 Normalized Acc (%)")
    ax2.set_title("VRAM vs Accuracy", loc="left")
    ax2.grid(True)
    fig.suptitle("GRPO-200 Precision Tradeoffs (MATH-500)", fontsize=12, fontweight="normal", y=0.98)
    _save(fig, "11_inference_pareto.png")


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
