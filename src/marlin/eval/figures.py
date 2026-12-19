"""Matplotlib figure generation for the Prompt 7 evaluation report. No
dedicated tests - thin wrappers around matplotlib, checked visually against
the real run's output PNGs (see `scripts/run_ablations.py`'s verification
command). Every figure states plainly, in its title, that the underlying
numbers are SIMULATION-BASED (see `marlin.fusion.simulate`'s docstring).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SIM_CAVEAT = "simulation-based: simulated AIS over real SAR ground truth"


def plot_metric_vs_sweep(
    df: pd.DataFrame,
    sweep_col: str,
    metric: str,
    out_path: Path,
    title: str,
    xlabel: str,
) -> None:
    """One line plot: mean `metric` (with +/- 1 std error band) vs
    `sweep_col`'s distinct values, across every row sharing each value
    (e.g. different scenes/seeds)."""
    grouped = df.groupby(sweep_col)[metric].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(grouped[sweep_col], grouped["mean"], marker="o", color="#2b6cb0")
    ax.fill_between(
        grouped[sweep_col],
        grouped["mean"] - grouped["std"].fillna(0.0),
        grouped["mean"] + grouped["std"].fillna(0.0),
        alpha=0.2,
        color="#2b6cb0",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(metric)
    ax.set_title(f"{title}\n({SIM_CAVEAT})", fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reliability_diagram(bins: list[dict], ece: float, out_path: Path, title: str) -> None:
    """Reliability diagram: empirical accuracy vs mean predicted confidence
    per bin, against the perfect-calibration diagonal, with ECE in the
    title."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect calibration")
    if bins:
        confidences = [b["mean_confidence"] for b in bins]
        accuracies = [b["empirical_accuracy"] for b in bins]
        counts = [b["count"] for b in bins]
        ax.scatter(confidences, accuracies, s=[20 + c for c in counts], color="#c0392b")
        ax.plot(confidences, accuracies, color="#c0392b", alpha=0.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("mean predicted confidence")
    ax.set_ylabel("empirical accuracy")
    ax.set_title(f"{title} (ECE={ece:.3f})\n({SIM_CAVEAT})", fontsize=10)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ablation_bars(ablation_results: list[dict], out_path: Path) -> None:
    """One bar per ablation: mean metric difference (variant_a - variant_b),
    with a 95% CI error bar. In every A1-A4 pairing, `variant_b` is the more
    complex/"proposed" method being tested against `variant_a`'s simpler
    baseline, so the proposed method wins when the bar is negative. Colored
    so a win *for the proposed method* is blue only when significant;
    anything else (baseline wins, or not significant either way) is red -
    a non-significant or reversed result stays visible, not hidden, per the
    task's "say so" rule."""
    labels = [r["label"] for r in ablation_results]
    means = [r["mean_diff"] for r in ablation_results]
    lower_err = [r["mean_diff"] - r["ci_low"] for r in ablation_results]
    upper_err = [r["ci_high"] - r["mean_diff"] for r in ablation_results]
    colors = [
        "#2b6cb0" if r["significant"] and r["mean_diff"] < 0 else "#c0392b"
        for r in ablation_results
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(labels, means, yerr=[lower_err, upper_err], color=colors, capsize=5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("mean F1 difference: baseline (A) - proposed (B)\n(negative = B wins)")
    ax.set_title(f"Ablations A1-A4: F1 difference\n({SIM_CAVEAT})", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", labelrotation=15)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
