"""Cross-model, pitfall, C3-ablation, and subgroup comparison figures."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from src.reporting.figures._style import save_figure

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

__all__ = [
    "plot_p1_model_comparison",
    "plot_p2_pitfall_inflation",
    "plot_p5_c3_ablations",
    "plot_p6_subgroup_fairness",
]


def plot_p1_model_comparison(summary_df: pd.DataFrame, figures_dir: Path) -> str:
    """Plot 300-dpi AUC comparison across models, variants, and feature sets."""
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    column_keys = ["variant", "feature_set"]
    if "scaler" in summary_df.columns:
        scaler_values = summary_df["scaler"].astype("category").cat.categories
        if scaler_values.size > 1:
            column_keys.append("scaler")
    grouped = summary_df.pivot_table(
        index="model", columns=column_keys, values="auc_mean"
    )
    grouped.plot(kind="bar", ax=ax)
    ax.set_title("Phase P1: Repeated 5x5 CV ROC-AUC Across Variants & Feature Sets")
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(max(0.65, float(grouped.min().min()) - 0.03), 0.85)
    ax.legend(title="(" + ", ".join(column_keys) + ")", fontsize=8)
    plt.xticks(rotation=25, ha="right")
    return save_figure(fig, figures_dir / "p1_model_auc_comparison.png")


def plot_p2_pitfall_inflation(pitfall_df: pd.DataFrame, figures_dir: Path) -> str:
    """Plot metric inflation (AUC delta) caused by common ML pitfalls."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    ordered = pitfall_df.sort_values("delta_auc_vs_clean", ascending=True)
    colors = [
        "#d95f02" if val > 0 else "#1b9e77" for val in ordered["delta_auc_vs_clean"]
    ]
    ax.barh(ordered["pitfall"], ordered["delta_auc_vs_clean"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Phase P2: ROC-AUC Distortion Relative to Leakage-Free Protocol")
    ax.set_xlabel("AUC Difference vs. Clean Protocol")
    return save_figure(fig, figures_dir / "p2_pitfall_auc_inflation.png")


def plot_p5_c3_ablations(ablation_df: pd.DataFrame, figures_dir: Path) -> str:
    """Plot C3-A (Monotonic) and C3-B (Confident Learning) ablation AUC/ECE."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=300)
    axes[0].bar(ablation_df["configuration"], ablation_df["auc_mean"], color="#386cb0")
    axes[0].set_title("C3 Ablation: ROC-AUC")
    axes[0].tick_params(axis="x", rotation=20, labelsize=8)
    axes[0].set_ylim(max(0.7, float(ablation_df["auc_mean"].min()) - 0.02), 0.85)

    axes[1].bar(ablation_df["configuration"], ablation_df["ece_mean"], color="#d95f02")
    axes[1].set_title("C3 Ablation: Adaptive ECE (Lower is Better)")
    axes[1].tick_params(axis="x", rotation=20, labelsize=8)
    return save_figure(fig, figures_dir / "p5_c3_ablation_comparison.png")


def plot_p6_subgroup_fairness(subgroup_df: pd.DataFrame, figures_dir: Path) -> str:
    """Plot TPR, FPR, and ECE across clinical subgroups (summary with means)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), dpi=300)
    labels = [
        f"{a}:{v}"
        for a, v in zip(
            subgroup_df["group_axis"], subgroup_df["group_value"], strict=True
        )
    ]
    x = np.arange(len(labels))
    axes[0].bar(
        x - 0.18,
        subgroup_df["tpr_mean"],
        width=0.35,
        label="TPR (Sensitivity)",
    )
    axes[0].bar(
        x + 0.18,
        subgroup_df["fpr_mean"],
        width=0.35,
        label="FPR (1-Specificity)",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    axes[0].set_title("Phase P6: Equalized-Odds Rates by Subgroup")
    axes[0].legend(fontsize=8)

    axes[1].bar(x, subgroup_df["ece_mean"], color="#7570b3")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    axes[1].set_title("Phase P6: Adaptive ECE by Subgroup")
    return save_figure(fig, figures_dir / "p6_subgroup_fairness.png")
