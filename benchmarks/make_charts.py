#!/usr/bin/env python3
"""Generate clean white paper-style PNG charts from fastsft GPU benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR = Path(__file__).resolve().parent / "charts"

DARK, MUTED, GRID = "#222222", "#555555", "#e0e0e0"
GRAY, BLUE, GREEN, ORANGE = "#9aa0a6", "#3b6ea5", "#4e8c6f", "#c9853b"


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
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "normal",
        "legend.frameon": False,
        "legend.fontsize": 9,
    })


def _save(fig, name: str) -> None:
    path = OUT_DIR / name
    fig.tight_layout(pad=1.2)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


def chart_unsloth_compare(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.2))
    # Left: RMSNorm
    rows = data["rmsnorm"]
    labels = [r["shape"] for r in rows]
    x, w = np.arange(len(labels)), 0.26
    for i, (lbl, field, col) in enumerate([
        ("PyTorch eager", "eager_ms", GRAY),
        ("fastsft Triton", "fastsft_ms", BLUE),
        ("Unsloth Triton", "unsloth_ms", GREEN),
    ]):
        vals = [r[field] for r in rows]
        bars = ax1.bar(x + (i - 1) * w, vals, w, label=lbl, color=col)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3, color=MUTED)
    ax1.set_xticks(x, labels)
    ax1.set_ylabel("Latency (ms, lower is better)")
    ax1.set_title("RMSNorm (bf16 fwd+bwd)", loc="left", pad=8)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left")

    # Right: Cross-Entropy (including inplace=True)
    rows = data["cross_entropy"]
    labels = [r["shape"] for r in rows]
    x, w = np.arange(len(labels)), 0.20
    for i, (lbl, field, col) in enumerate([
        ("PyTorch eager", "eager_ms", GRAY),
        ("fastsft (out)", "fastsft_ms", "#7aa0c4"),
        ("fastsft (inplace)", "fastsft_inplace_ms", BLUE),
        ("Unsloth Triton", "unsloth_ms", GREEN),
    ]):
        vals = [r[field] for r in rows]
        bars = ax2.bar(x + (i - 1.5) * w, vals, w, label=lbl, color=col)
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h, f"{h:.2f}", ha="center", va="bottom", fontsize=7.1, color=MUTED)
    ax2.set_xticks(x, labels)
    ax2.set_ylabel("Latency (ms, lower is better)")
    ax2.set_title("Cross-Entropy (bf16 fwd+bwd)", loc="left", pad=8)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", fontsize=8)
    _save(fig, "01_kernels_vs_unsloth.png")


def chart_linear_ce_vram(data: dict) -> None:
    rows = data["linear_ce"]
    labels = [r["shape"].replace("N=", "").replace(",D=1536,V=", " x ").replace(",c=256", "") for r in rows]
    x, w = np.arange(len(labels)), 0.26
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    for i, (lbl, field, col) in enumerate([
        ("Eager fp32 logits", "eager_mb", GRAY),
        ("fastsft chunked_fast", "chunked_fast_mb", BLUE),
        ("fastsft chunked_recomp", "chunked_recomp_mb", GREEN),
    ]):
        vals = [r[field] / 1024.0 for r in rows]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=lbl, color=col)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.06, f"{h:.2f}G", ha="center", va="bottom", fontsize=7.8, color=MUTED)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 6.0)
    ax.set_ylabel("Peak VRAM (GB, lower is better)")
    ax.set_title("Chunked Linear+CE Peak VRAM (D=1536, chunk=256)", loc="left", pad=8)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left")
    _save(fig, "02_chunked_ce_vram.png")


def chart_training_tradeoff(data: dict) -> None:
    rows = data["results"]
    names = [r["profile"] for r in rows]
    tps = [r["tokens_per_sec"] for r in rows]
    vram = [r["peak_vram_gb"] for r in rows]
    x = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0))
    b1 = ax1.bar(x, tps, 0.55, color=[GRAY, BLUE, GREEN, ORANGE])
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 180, f"{b.get_height():,.0f}", ha="center", fontsize=8, color=MUTED)
    ax1.set_xticks(x, names)
    ax1.set_ylim(0, max(tps) * 1.18)
    ax1.set_ylabel("Tokens / sec (higher is better)")
    ax1.set_title("Training Throughput", loc="left", pad=8)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)

    b2 = ax2.bar(x, vram, 0.55, color=[GRAY, BLUE, GREEN, ORANGE])
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.06, f"{b.get_height():.2f}G", ha="center", fontsize=8, color=MUTED)
    ax2.set_xticks(x, names)
    ax2.set_ylim(0, max(vram) * 1.2)
    ax2.set_ylabel("Peak VRAM (GB, lower is better)")
    ax2.set_title("Peak Training VRAM", loc="left", pad=8)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    _save(fig, "03_training_tradeoffs.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _setup()
    chart_unsloth_compare(json.loads((RES_DIR / "unsloth_compare.json").read_text()))
    chart_linear_ce_vram(json.loads((RES_DIR / "kernel_bench.json").read_text()))
    chart_training_tradeoff(json.loads((RES_DIR / "training_bench.json").read_text()))


if __name__ == "__main__":
    main()
