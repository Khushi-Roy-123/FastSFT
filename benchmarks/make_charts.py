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

    # Right: Cross-Entropy (inplace=True vs Unsloth)
    rows = data["cross_entropy"]
    labels = [r["shape"] for r in rows]
    x, w = np.arange(len(labels)), 0.26
    for i, (lbl, field, col) in enumerate([
        ("PyTorch eager", "eager_ms", GRAY),
        ("fastsft (inplace)", "fastsft_inplace_ms", BLUE),
        ("Unsloth Triton", "unsloth_ms", GREEN),
    ]):
        vals = [r[field] for r in rows]
        bars = ax2.bar(x + (i - 1) * w, vals, w, label=lbl, color=col)
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3, color=MUTED)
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


def chart_full_qwen_1k(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.1))

    # Left: 50-step binned train loss + val_500 eval loss
    b_steps = [b["step"] for b in data["bins_50"]]
    b_loss = [b["mean_loss"] for b in data["bins_50"]]
    e_steps = [e["step"] for e in data["eval_history"]]
    e_loss = [e["eval_loss"] for e in data["eval_history"]]
    u_steps = [e["step"] for e in data["unsloth_eval_history"]]
    u_loss = [e["eval_loss"] for e in data["unsloth_eval_history"]]

    ax1.plot(b_steps, b_loss, color=BLUE, alpha=0.45, linewidth=1.4, label="fastsft train (50-step avg)")
    ax1.plot(e_steps, e_loss, color=BLUE, marker="o", markersize=5, linewidth=1.8, label="fastsft val_500 (tok-weighted)")
    ax1.plot(u_steps, u_loss, color=GREEN, marker="s", markersize=4.5, linewidth=1.5, linestyle="--", label="Unsloth val_500 (sample-mean)")
    ax1.set_xlabel("Training step")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.set_title("Qwen2.5-1.5B 1k-step loss", loc="left", pad=8)
    ax1.set_ylim(0.435, 0.512)
    ax1.set_xticks([0, 250, 500, 750, 1000])
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=8)

    # Right: step time across quartiles vs archived Unsloth mean
    qs = data["quartiles"]
    labels = [q["range"] for q in qs]
    vals = [q["avg_step_sec"] for q in qs]
    x = np.arange(len(labels))
    bars = ax2.bar(x, vals, 0.56, color=BLUE, label="fastsft (bf16, smart every_4)")
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h - 0.35, f"{h:.2f}s", ha="center", va="top", fontsize=8.4, color="white")
    u_ref = data["unsloth_archived_ref"]["sec_per_step"]
    ax2.axhline(u_ref, color=GREEN, linestyle="--", linewidth=1.6, label=f"Unsloth NF4 avg ({u_ref:.2f}s)")
    ax2.set_xticks(x, labels)
    ax2.set_xlabel("Step range")
    ax2.set_ylabel("Seconds / step (lower is better)")
    ax2.set_title("Step time across run (thermal drift)", loc="left", pad=8)
    ax2.set_ylim(0, 7.9)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper center", ncol=1, fontsize=8)
    _save(fig, "04_full_qwen_1k.png")


def chart_math500_compare(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.1))
    base = data["base_ref"]
    unsloth = data["unsloth_1k_nf4_ref"]

    # Left: overall metrics
    metrics = ["Strict Acc", "Norm Acc", "\\boxed{}", "EOS Stop"]
    b_vals = [base["strict_accuracy_pct"], base["norm_accuracy_pct"], base["boxed_rate_all_pct"], base["eos_stop_rate_pct"]]
    u_vals = [unsloth["strict_accuracy_pct"], unsloth["norm_accuracy_pct"], unsloth["boxed_rate_all_pct"], unsloth["eos_stop_rate_pct"]]
    f_vals = [data["strict_accuracy_pct"], data["norm_accuracy_pct"], data["boxed_rate_all_pct"], data["eos_stop_rate_pct"]]
    x, w = np.arange(len(metrics)), 0.26
    for i, (lbl, vals, col) in enumerate([
        ("Base (Qwen2.5-1.5B)", b_vals, GRAY),
        ("Unsloth 1k (NF4)", u_vals, GREEN),
        ("fastsft 1k (bf16)", f_vals, BLUE),
    ]):
        bars = ax1.bar(x + (i - 1) * w, vals, w, label=lbl, color=col)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, color=MUTED)
    ax1.set_xticks(x, metrics)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("MATH-500 overall (n=500, greedy)", loc="left", pad=8)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", fontsize=8)

    # Right: L1-L5 normalized accuracy
    lvls = ["math500_L1", "math500_L2", "math500_L3", "math500_L4", "math500_L5"]
    lbls = ["L1", "L2", "L3", "L4", "L5"]
    bl = [base["per_level_norm_pct"][k] for k in lvls]
    ul = [unsloth["per_level_norm_pct"][k] for k in lvls]
    fl = [data["per_level"][k]["norm_pct"] for k in lvls]
    x, w = np.arange(len(lbls)), 0.26
    for i, (lbl, vals, col) in enumerate([
        ("Base", bl, GRAY),
        ("Unsloth 1k (NF4)", ul, GREEN),
        ("fastsft 1k (bf16)", fl, BLUE),
    ]):
        bars = ax2.bar(x + (i - 1) * w, vals, w, label=lbl, color=col)
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2, color=MUTED)
    ax2.set_xticks(x, lbls)
    ax2.set_ylim(0, 95)
    ax2.set_ylabel("Normalized accuracy (%)")
    ax2.set_title("MATH-500 by difficulty level", loc="left", pad=8)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", fontsize=8)
    _save(fig, "05_math500_fastsft_vs_unsloth.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _setup()
    chart_unsloth_compare(json.loads((RES_DIR / "unsloth_compare.json").read_text()))
    chart_linear_ce_vram(json.loads((RES_DIR / "kernel_bench.json").read_text()))
    chart_training_tradeoff(json.loads((RES_DIR / "training_bench.json").read_text()))
    if (RES_DIR / "full_qwen15b_1k.json").is_file():
        chart_full_qwen_1k(json.loads((RES_DIR / "full_qwen15b_1k.json").read_text()))
    if (RES_DIR / "fastsft_1k_bf16_math500.json").is_file():
        chart_math500_compare(json.loads((RES_DIR / "fastsft_1k_bf16_math500.json").read_text()))


if __name__ == "__main__":
    main()
