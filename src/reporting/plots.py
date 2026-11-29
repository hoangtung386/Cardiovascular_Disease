"""300-dpi matplotlib plotting routines for Phases P0 through P7."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.subgroups import assign_subgroup_labels

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pandas as pd

mpl.use("Agg")


def _save_figure(fig: mpl.figure.Figure, out_path: Path) -> str:
    """Apply tight layout, save at 300 dpi, close figure, and return string path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return str(out_path)


def plot_p0_eda_figures(
    df_clean: pd.DataFrame,
    anomaly_summary: dict[str, Any],
    figures_dir: Path,
    *,
    age_bins: Sequence[float] = (0.0, 45.0, 55.0, 120.0),
    age_labels: Sequence[str] = ("<45", "45-54", "55+"),
) -> list[str]:
    """Generate 300-dpi P0 EDA and anomaly audit figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    bp_breakdown = anomaly_summary["ap_hi_lt_ap_lo_breakdown"]
    total_bp_lt = int(anomaly_summary["ap_hi_lt_ap_lo_total"])
    labels = [
        "Neg/Zero\nBP",
        "ap_lo >= 1000\n(extra zero)",
        "ap_hi [1,25]\n(missing zero)",
        "Plausible swap\n(SBP < DBP)",
        "Other\n(SBP < DBP)",
    ]
    counts = [
        bp_breakdown["negative_or_zero_bp"],
        bp_breakdown["ap_lo_ge_1000_extra_zero_typo"],
        bp_breakdown["ap_hi_1_to_25_missing_zero_typo"],
        bp_breakdown["plausible_swapped_bp"],
        bp_breakdown["other_ap_hi_lt_ap_lo"],
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3), dpi=300)
    colors = ["#e7298a", "#2b5c8f", "#d95f02", "#7570b3", "#66a61e"]
    axes[0].bar(labels, counts, color=colors)
    axes[0].set_title(f"Decomposition of ap_hi < ap_lo Rows (n={total_bp_lt:,})")
    axes[0].set_ylabel("Row count")
    axes[0].tick_params(axis="x", labelsize=8)
    for idx, val in enumerate(counts):
        axes[0].text(idx, val + max(counts) * 0.02, str(val), ha="center", fontsize=8)

    axes[1].scatter(
        df_clean["ap_lo"],
        df_clean["ap_hi"],
        c=df_clean["cardio"],
        cmap="coolwarm",
        alpha=0.18,
        s=8,
        rasterized=True,
    )
    axes[1].set_title("CLEAN Cohort: Systolic vs. Diastolic BP")
    axes[1].set_xlabel("ap_lo (mmHg)")
    axes[1].set_ylabel("ap_hi (mmHg)")
    generated.append(
        _save_figure(fig, figures_dir / "p0_bp_anomalies_and_clean_scatter.png")
    )

    subgroups = assign_subgroup_labels(
        df_clean, age_bins=age_bins, age_labels=age_labels
    )
    merged = df_clean.assign(
        age_band=subgroups["age_band"],
        bp_group=subgroups["bp_group"],
    )

    fig2, axes2 = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)
    age_prev = merged.groupby("age_band")["cardio"].mean().reindex(list(age_labels))
    axes2[0].bar(age_prev.index, age_prev.to_numpy() * 100.0, color="#386cb0")
    axes2[0].set_title("CVD Prevalence by Age Band (CLEAN)")
    axes2[0].set_ylabel("cardio=1 (%)")
    axes2[0].set_ylim(0, 80)

    chol_prev = merged.groupby("cholesterol")["cardio"].mean()
    axes2[1].bar(
        [f"Level {k}" for k in chol_prev.index],
        chol_prev.to_numpy() * 100.0,
        color=["#66c2a5", "#fc8d62", "#e78ac3"],
    )
    axes2[1].set_title("CVD Prevalence by Cholesterol Tier (CLEAN)")
    axes2[1].set_ylabel("cardio=1 (%)")
    axes2[1].set_ylim(0, 90)
    generated.append(_save_figure(fig2, figures_dir / "p0_prevalence_by_subgroup.png"))

    return generated


def plot_p1_model_comparison(summary_df: pd.DataFrame, figures_dir: Path) -> str:
    """Plot 300-dpi AUC comparison across models, variants, and feature sets."""
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)

    grouped = summary_df.pivot_table(
        index="model", columns=["variant", "feature_set"], values="auc_mean"
    )
    grouped.plot(kind="bar", ax=ax)
    ax.set_title("Phase P1: Repeated 5x5 CV ROC-AUC Across Variants & Feature Sets")
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(max(0.65, float(grouped.min().min()) - 0.03), 0.85)
    ax.legend(title="(Variant, Features)", fontsize=8)
    plt.xticks(rotation=25, ha="right")
    return _save_figure(fig, figures_dir / "p1_model_auc_comparison.png")


def plot_p2_pitfall_inflation(pitfall_df: pd.DataFrame, figures_dir: Path) -> str:
    """Plot metric inflation (AUC / Accuracy delta) caused by common ML pitfalls."""
    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=300)
    ordered = pitfall_df.sort_values("auc_inflation_vs_clean", ascending=True)
    colors = [
        "#d95f02" if val > 0 else "#1b9e77" for val in ordered["auc_inflation_vs_clean"]
    ]
    ax.barh(ordered["pitfall"], ordered["auc_inflation_vs_clean"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Phase P2: ROC-AUC Distortion Relative to Leakage-Free Protocol")
    ax.set_xlabel("AUC Difference vs. Clean Protocol")
    return _save_figure(fig, figures_dir / "p2_pitfall_auc_inflation.png")


def plot_p3_reliability_diagrams(
    curves: dict[str, list[tuple[float, float, int]]],
    figures_dir: Path,
) -> str:
    """Plot 300-dpi reliability diagram comparing uncalibrated vs. calibrated curves."""
    fig, ax = plt.subplots(figsize=(6.2, 5.5), dpi=300)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect calibration")
    for label, points in curves.items():
        if not points:
            continue
        confs = [p[0] for p in points]
        accs = [p[1] for p in points]
        ax.plot(confs, accs, marker="o", linewidth=1.6, markersize=4, label=label)
    ax.set_title("Phase P3: Reliability Diagrams (Adaptive Bins)")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Positive Rate")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize=8)
    return _save_figure(fig, figures_dir / "p3_reliability_diagrams.png")


def plot_p4_conformal_and_selective(
    risk_cov_df: pd.DataFrame,
    mondrian_df: pd.DataFrame,
    figures_dir: Path,
) -> list[str]:
    """Plot selective risk-coverage curve and Mondrian group coverage bars."""
    generated: list[str] = []

    fig1, ax1 = plt.subplots(figsize=(6.5, 4.5), dpi=300)
    ax1.plot(
        risk_cov_df["coverage"],
        risk_cov_df["risk"],
        marker="o",
        linewidth=1.8,
        color="#2b5c8f",
    )
    ax1.set_title("Phase P4: Selective Prediction Risk-Coverage Curve")
    ax1.set_xlabel("Coverage (Fraction Accepted)")
    ax1.set_ylabel("Selective Risk (1 - Accuracy)")
    ax1.grid(alpha=0.25)
    generated.append(_save_figure(fig1, figures_dir / "p4_risk_coverage_curve.png"))

    if not mondrian_df.empty:
        fig2, ax2 = plt.subplots(figsize=(8.5, 4.5), dpi=300)
        min_cov = mondrian_df["target_coverage"].min()
        sub = mondrian_df[mondrian_df["target_coverage"] == min_cov]
        x = np.arange(len(sub))
        ax2.bar(x - 0.18, sub["split_coverage"], width=0.35, label="Split (Marginal)")
        ax2.bar(x + 0.18, sub["mondrian_coverage"], width=0.35, label="Mondrian")
        target_c = float(sub["target_coverage"].iloc[0])
        ax2.axhline(
            target_c, color="red", linestyle="--", linewidth=1.0, label="Target"
        )
        ax2.set_xticks(x)
        tick_labels = [
            f"{a}:{v}"
            for a, v in zip(sub["group_axis"], sub["group_value"], strict=True)
        ]
        ax2.set_xticklabels(tick_labels, rotation=25, ha="right", fontsize=8)
        ax2.set_ylim(0.7, 1.02)
        ax2.set_ylabel("Empirical Coverage")
        ax2.set_title("Phase P4: Group Coverage — Split vs. Mondrian")
        ax2.legend(fontsize=8)
        generated.append(
            _save_figure(fig2, figures_dir / "p4_mondrian_group_coverage.png")
        )

    return generated


def plot_p5_c3_ablations(ablation_df: pd.DataFrame, figures_dir: Path) -> str:
    """Plot C3-A (Monotonic) & C3-B (Confident Learning) ablation AUC/ECE."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=300)
    axes[0].bar(ablation_df["configuration"], ablation_df["auc_mean"], color="#386cb0")
    axes[0].set_title("C3 Ablation: ROC-AUC")
    axes[0].tick_params(axis="x", rotation=20, labelsize=8)
    axes[0].set_ylim(max(0.7, float(ablation_df["auc_mean"].min()) - 0.02), 0.85)

    axes[1].bar(ablation_df["configuration"], ablation_df["ece_mean"], color="#d95f02")
    axes[1].set_title("C3 Ablation: Adaptive ECE (Lower is Better)")
    axes[1].tick_params(axis="x", rotation=20, labelsize=8)
    return _save_figure(fig, figures_dir / "p5_c3_ablation_comparison.png")


def plot_p6_subgroup_fairness(subgroup_df: pd.DataFrame, figures_dir: Path) -> str:
    """Plot TPR, FPR, and ECE across clinical subgroups."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), dpi=300)
    labels = [
        f"{a}:{v}"
        for a, v in zip(
            subgroup_df["group_axis"], subgroup_df["group_value"], strict=True
        )
    ]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.18, subgroup_df["tpr"], width=0.35, label="TPR (Sensitivity)")
    axes[0].bar(x + 0.18, subgroup_df["fpr"], width=0.35, label="FPR (1-Specificity)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    axes[0].set_title("Phase P6: Equalized-Odds Rates by Subgroup")
    axes[0].legend(fontsize=8)

    axes[1].bar(x, subgroup_df["ece"], color="#7570b3")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    axes[1].set_title("Phase P6: Adaptive ECE by Subgroup")
    return _save_figure(fig, figures_dir / "p6_subgroup_fairness.png")


def plot_p7_shap_importance(shap_summary_df: pd.DataFrame, figures_dir: Path) -> str:
    """Plot top-15 global mean(|SHAP|) feature attributions."""
    top = shap_summary_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=300)
    colors = ["#d95f02" if r > 0 else "#2b5c8f" for r in top["direction_spearman_r"]]
    ax.barh(top["feature"], top["mean_abs_shap"], color=colors)
    ax.set_title("Phase P7: Global SHAP Importance (Orange=Positive, Blue=Negative)")
    ax.set_xlabel("mean(|SHAP value|)")
    return _save_figure(fig, figures_dir / "p7_shap_global_importance.png")
