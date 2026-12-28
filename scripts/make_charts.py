#!/usr/bin/env python3
"""Generate individual publication-quality PNG charts for all saved benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_DIR / "outputs" / "charts"

BG = "#0f1117"
PANEL = "#161b22"
GRID = "#2d333b"
FG = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#3b82f6"
GREEN = "#10b981"
AMBER = "#f59e0b"
PURPLE = "#8b5cf6"
RED = "#ef4444"
CYAN = "#06b6d4"


def _load_json(rel: str) -> dict:
    return json.loads((PROJECT_DIR / rel).read_text(encoding="utf-8"))


def _acc_given_boxed(rel: str) -> float:
    rows = [json.loads(l) for l in (PROJECT_DIR / rel).read_text(encoding="utf-8").splitlines() if l.strip()]
    bx = [r for r in rows if r["has_boxed"]]
    return round(100.0 * sum(r["correct_norm"] for r in bx) / len(bx), 1)


def _setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": GRID,
        "axes.labelcolor": FG,
        "text.color": FG,
        "xtick.color": FG,
        "ytick.color": MUTED,
        "grid.color": GRID,
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
        "legend.facecolor": PANEL,
        "legend.edgecolor": GRID,
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
    })


def _bar_labels(ax, bars, fmt="{:.1f}", fontsize=8.5, dy=3) -> None:
    for b in bars:
        h = b.get_height()
        ax.annotate(
            fmt.format(h),
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center", va="bottom", fontsize=fontsize, color=FG, fontweight="bold",
        )


def _save(fig, name: str, rect=(0, 0.03, 1, 0.96)) -> Path:
    path = OUT_DIR / name
    fig.tight_layout(pad=1.2, rect=rect)
    fig.savefig(path, dpi=180, facecolor=BG)
    plt.close(fig)
    print(f"Saved {path}")
    return path


def chart_math500_overall(m_1k, m_1e, m_r1, m_r2) -> None:
    labels = ["Base", "QLoRA 1k", "QLoRA 1ep", "GRPO R1-200", "GRPO R2-150"]
    strict = [m_r1["base"]["strict_accuracy_pct"], m_1k["sft"]["strict_accuracy_pct"], m_1e["sft"]["strict_accuracy_pct"], m_r1["sft"]["strict_accuracy_pct"], m_r2["strict_accuracy_pct"]]
    norm = [m_r1["base"]["norm_accuracy_pct"], m_1k["sft"]["norm_accuracy_pct"], m_1e["sft"]["norm_accuracy_pct"], m_r1["sft"]["norm_accuracy_pct"], m_r2["norm_accuracy_pct"]]
    agb = [
        _acc_given_boxed("outputs/benchmarks/ext_grpo200_math500/base_predictions.jsonl"),
        _acc_given_boxed("outputs/benchmarks/ext_pilot1k_math500/sft_predictions.jsonl"),
        _acc_given_boxed("outputs/benchmarks/ext_1ep_math500/sft_predictions.jsonl"),
        _acc_given_boxed("outputs/benchmarks/ext_grpo200_math500/sft_predictions.jsonl"),
        _acc_given_boxed("outputs/benchmarks/ext_grpo_r2_150_math500/sft_predictions.jsonl"),
    ]
    x, w = np.arange(len(labels)), 0.26
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    _bar_labels(ax, ax.bar(x - w, strict, w, label="Strict %", color=BLUE))
    _bar_labels(ax, ax.bar(x, norm, w, label="Normalized %", color=GREEN))
    _bar_labels(ax, ax.bar(x + w, agb, w, label="Acc | boxed %", color=PURPLE))
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 56)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("MATH-500 Overall Progression (n=500, greedy, max_new=1024)", pad=12)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(ncol=3, loc="upper left", frameon=True)
    fig.text(0.5, 0.01, "GRPO R1-200 beats 1ep SFT by +3.8 pp strict (p=0.020) and +3.4 pp norm (p=0.040). Acc | boxed jumped 41.7% to 46.6%.", ha="center", fontsize=8.5, color=MUTED)
    _save(fig, "01_math500_overall.png")


def chart_math500_levels(m_1k, m_1e, m_r1) -> None:
    r2_rows = [json.loads(l) for l in (PROJECT_DIR / "outputs/benchmarks/ext_grpo_r2_150_math500/sft_predictions.jsonl").read_text().splitlines() if l.strip()]
    lvs = [f"math500_L{i}" for i in range(1, 6)]
    labels = [f"L{i}\n(n={m_r1['per_source_boxed'][lv]['n_boxed']})" for i, lv in enumerate(lvs, 1)]
    series = [
        ("Base", MUTED, [m_r1["per_source_boxed"][lv]["base_norm_pct"] for lv in lvs]),
        ("QLoRA 1k", CYAN, [m_1k["per_source_boxed"][lv]["sft_norm_pct"] for lv in lvs]),
        ("QLoRA 1ep", AMBER, [m_1e["per_source_boxed"][lv]["sft_norm_pct"] for lv in lvs]),
        ("GRPO R1-200", GREEN, [m_r1["per_source_boxed"][lv]["sft_norm_pct"] for lv in lvs]),
        ("GRPO R2-150", RED, [round(100 * sum(r["correct_norm"] for r in r2_rows if r["source"] == lv) / sum(r["source"] == lv for r in r2_rows), 1) for lv in lvs]),
    ]
    x, w = np.arange(len(lvs)), 0.165
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for i, (name, col, vals) in enumerate(series):
        bars = ax.bar(x + (i - 2) * w, vals, w, label=name, color=col)
        _bar_labels(ax, bars, fontsize=7.5, dy=2)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 96)
    ax.set_ylabel("Normalized Accuracy (%)")
    ax.set_title("MATH-500 Difficulty Breakdown: L1 to L5 (Normalized %)", pad=12)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(ncol=5, loc="upper right", frameon=True)
    fig.text(0.5, 0.01, "R1-200 leads L2 (65.6%) and hardest L5 (19.4%). R2-150 (beta=0.0) hit 83.7% on L1 and 52.4% on L3, but drifted on L2 (-10 problems).", ha="center", fontsize=8.5, color=MUTED)
    _save(fig, "02_math500_levels.png")


def chart_gsm8k(g_1k, g_r1, g_bf16) -> None:
    labels = ["Base", "QLoRA 1k", "GRPO R1-200\n(nf4+LoRA)", "GRPO R1-200\n(bf16 merged)"]
    series = [
        ("Strict %", BLUE, [g_1k["base"]["strict_accuracy_pct"], g_1k["sft"]["strict_accuracy_pct"], g_r1["strict_accuracy_pct"], g_bf16["strict_accuracy_pct"]]),
        ("Normalized %", GREEN, [g_1k["base"]["norm_accuracy_pct"], g_1k["sft"]["norm_accuracy_pct"], g_r1["norm_accuracy_pct"], g_bf16["norm_accuracy_pct"]]),
        ("boxed %", AMBER, [g_1k["base"]["boxed_rate_all_pct"], g_1k["sft"]["boxed_rate_all_pct"], g_r1["boxed_rate_all_pct"], g_bf16["boxed_rate_all_pct"]]),
        ("EOS %", PURPLE, [g_1k["base"]["eos_stop_rate_pct"], g_1k["sft"]["eos_stop_rate_pct"], g_r1["eos_stop_rate_pct"], g_bf16["eos_stop_rate_pct"]]),
    ]
    x, w = np.arange(len(labels)), 0.19
    fig, ax = plt.subplots(figsize=(9.8, 5.1))
    for i, (name, col, vals) in enumerate(series):
        _bar_labels(ax, ax.bar(x + (i - 1.5) * w, vals, w, label=name, color=col), fontsize=7.8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("GSM8K test Benchmark (n=1,319, greedy, max_new=1024)", pad=12)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper left", frameon=True)
    fig.text(0.5, 0.01, "bf16 merged hits 49.1% strict / 65.1% norm (statistical tie vs nf4+LoRA, p=0.37 norm / 0.95 strict). Both reach ~98% boxed and >99.3% EOS.", ha="center", fontsize=8.3, color=MUTED)
    _save(fig, "03_gsm8k_test.png")


def chart_eval_loss(e_1k, e_1e) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    s1, l1 = zip(*[(e["step"], e["eval_loss"]) for e in e_1k["eval_entries"]])
    s2, l2 = zip(*[(e["step"], e["eval_loss"]) for e in e_1e["eval_entries"]])
    ax.plot(s1, l1, marker="o", linewidth=2.2, color=CYAN, label="QLoRA 1k (0.32 ep)")
    ax.plot(s2, l2, marker="o", linewidth=2.2, color=BLUE, label="QLoRA 1ep (full)")
    ax.annotate("best 0.4408 @ step 3000", xy=(3000, 0.4408), xytext=(2150, 0.4465),
                arrowprops=dict(arrowstyle="->", color=FG, lw=1.1), fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Validation Loss (val_500)")
    ax.set_title("SFT Validation Loss Curve (val_500, plateau motivates GRPO)", pad=12)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True)
    _save(fig, "04_sft_eval_loss.png")


def chart_val2000(v_1k) -> None:
    rows = [(f"{k} (n={v['n_boxed']})", v["base_norm_pct"], v["sft_norm_pct"]) for k, v in v_1k["per_source_boxed"].items()]
    rows.sort(key=lambda r: r[2])
    labels, base, sft = zip(*rows)
    y, h = np.arange(len(labels)), 0.36
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.barh(y - h / 2, base, h, label="Base", color=MUTED)
    bars = ax.barh(y + h / 2, sft, h, label="QLoRA 1k", color=BLUE)
    for b in bars:
        w = b.get_width()
        ax.text(w + 1.0, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5, fontweight="bold", color=FG)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 82)
    ax.set_xlabel("Normalized Accuracy (%)")
    ax.set_title("In-Distribution val_2000 Per-Source Breakdown (n=1,913 boxed)", pad=12)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True)
    _save(fig, "05_val2000_sources.png")


def chart_vram_speed() -> None:
    names = ["QLoRA SFT\n(Unsloth)", "GRPO R2\n(Unsloth)", "QDoRA 4-bit\n(HF+PEFT)", "DoRA bf16\n(HF+PEFT)"]
    alloc = [4.21, 1.76, 4.76, 5.65]
    resv = [4.60, 1.97, 7.66, 7.81]
    spd = [5.5, 26.0, 31.4, 29.2]
    y = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.6))
    h = 0.35
    ax1.barh(y - h / 2, alloc, h, label="Peak Alloc (GB)", color=GREEN)
    b_res = ax1.barh(y + h / 2, resv, h, label="Peak Reserved (GB)", color=AMBER)
    ax1.axvline(7.53, color=RED, linestyle="--", linewidth=1.6, label="Usable cap 7.53 GB")
    for b in b_res:
        ax1.text(b.get_width() + 0.12, b.get_y() + b.get_height() / 2, f"{b.get_width():.2f}G", va="center", fontsize=8, fontweight="bold")
    ax1.set_yticks(y, names)
    ax1.set_xlim(0, 9.2)
    ax1.set_xlabel("VRAM (GB)")
    ax1.set_title("Peak VRAM (RTX 5050 8 GB)")
    ax1.grid(axis="x")
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=7.5, frameon=True)

    b_sp = ax2.barh(y, spd, 0.5, color=PURPLE)
    for b in b_sp:
        ax2.text(b.get_width() + 0.6, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}s", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_yticks(y, names)
    ax2.set_xlim(0, 38)
    ax2.set_xlabel("Seconds per step (lower is faster)")
    ax2.set_title("Training Speed (sec / step)")
    ax2.grid(axis="x")
    ax2.set_axisbelow(True)
    fig.suptitle("8 GB GPU Hardware Benchmarks: Unsloth vs HF+PEFT", fontsize=13, fontweight="bold", y=0.98)
    _save(fig, "06_vram_and_speed.png", rect=(0, 0.06, 1, 0.94))


def chart_test99(t_1k) -> None:
    metrics = ["Strict Accuracy %", "boxed Rate %", "EOS Stop Rate %"]
    base = [t_1k["base"]["accuracy_pct"], t_1k["base"]["boxed_rate_pct"], t_1k["base"]["eos_stop_rate_pct"]]
    sft = [t_1k["sft"]["accuracy_pct"], t_1k["sft"]["boxed_rate_pct"], t_1k["sft"]["eos_stop_rate_pct"]]
    x, w = np.arange(len(metrics)), 0.30
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    _bar_labels(ax, ax.bar(x - w / 2, base, w, label="Base", color=MUTED))
    _bar_labels(ax, ax.bar(x + w / 2, sft, w, label="QLoRA 1k", color=BLUE))
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Official test_99 Split: Base vs QLoRA 1k (n=99)", pad=12)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True)
    _save(fig, "07_test99_summary.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()
    chart_math500_overall(
        _load_json("outputs/benchmarks/ext_pilot1k_math500/summary.json"),
        _load_json("outputs/benchmarks/ext_1ep_math500/summary.json"),
        _load_json("outputs/benchmarks/ext_grpo200_math500/summary.json"),
        _load_json("outputs/benchmarks/ext_grpo_r2_150_math500/summary.json"),
    )
    chart_math500_levels(
        _load_json("outputs/benchmarks/ext_pilot1k_math500/summary.json"),
        _load_json("outputs/benchmarks/ext_1ep_math500/summary.json"),
        _load_json("outputs/benchmarks/ext_grpo200_math500/summary.json"),
    )
    chart_gsm8k(
        _load_json("outputs/benchmarks/ext_pilot1k_gsm8k/summary.json"),
        _load_json("outputs/benchmarks/ext_grpo200_gsm8k/summary.json"),
        _load_json("outputs/benchmarks/inf_grpo200_bf16_gsm8k/summary.json"),
    )
    chart_eval_loss(
        _load_json("outputs/runs/pilot_8gb_1k_v2/eval_summary.json"),
        _load_json("outputs/runs/train50k_1ep_r16/eval_summary.json"),
    )
    chart_val2000(_load_json("outputs/benchmarks/audit_pilot1k_val2000/summary.json"))
    chart_vram_speed()
    chart_test99(_load_json("outputs/benchmarks/bench_pilot1k_test99/summary.json"))


if __name__ == "__main__":
    main()
