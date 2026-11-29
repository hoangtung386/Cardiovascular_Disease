"""Phase P0 EDA, anomaly, and outlier-distribution figures."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.subgroups import assign_subgroup_labels
from src.features.engineering import compute_bp_stage, compute_hypotension_flag
from src.reporting.figures._style import save_figure

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pandas as pd

__all__ = ["plot_p0_bp_outlier_distribution", "plot_p0_eda_figures"]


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
        save_figure(fig, figures_dir / "p0_bp_anomalies_and_clean_scatter.png")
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
    generated.append(save_figure(fig2, figures_dir / "p0_prevalence_by_subgroup.png"))

    fig3, axes3 = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=300)
    heat = merged.pivot_table(
        index="cholesterol",
        columns="age_band",
        values="cardio",
        aggfunc="mean",
    ).reindex(columns=list(age_labels))
    image = axes3[0].imshow(heat.to_numpy() * 100.0, cmap="viridis", aspect="auto")
    axes3[0].set_xticks(np.arange(heat.shape[1]))
    axes3[0].set_xticklabels(heat.columns, fontsize=8)
    axes3[0].set_yticks(np.arange(heat.shape[0]))
    axes3[0].set_yticklabels([f"Level {idx}" for idx in heat.index], fontsize=8)
    axes3[0].set_title("CVD Prevalence (%) by Cholesterol x Age Band")
    for row in range(heat.shape[0]):
        for col in range(heat.shape[1]):
            value = heat.to_numpy()[row, col]
            if np.isfinite(value):
                axes3[0].text(
                    col,
                    row,
                    f"{value * 100.0:.1f}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7,
                )
    fig3.colorbar(image, ax=axes3[0], fraction=0.046, pad=0.04)

    # Stage 0 mixes hypotension with truly normal BP: show both explicitly.
    bp_stage = compute_bp_stage(merged["ap_hi"], merged["ap_lo"])
    hypotensive = compute_hypotension_flag(merged["ap_hi"], merged["ap_lo"])
    stage_prev: list[float] = []
    stage_labels: list[str] = []
    for stage in range(5):
        mask = bp_stage == stage
        if stage == 0:
            for flag, label in ((1, "Stage0\nHypotensive"), (0, "Stage0\nNormal")):
                sub_mask = mask & (hypotensive == flag)
                if sub_mask.any():
                    stage_prev.append(
                        float(merged.loc[sub_mask, "cardio"].mean()) * 100
                    )
                    stage_labels.append(label)
            continue
        if mask.any():
            stage_prev.append(float(merged.loc[mask, "cardio"].mean()) * 100)
            stage_labels.append(f"Stage {stage}")
    axes3[1].bar(stage_labels, stage_prev, color="#7570b3")
    axes3[1].set_title("CVD Prevalence by BP Stage (CLEAN)")
    axes3[1].set_ylabel("cardio=1 (%)")
    axes3[1].tick_params(axis="x", labelsize=7)
    generated.append(save_figure(fig3, figures_dir / "p0_bp_stage_prevalence.png"))

    return generated


def plot_p0_bp_outlier_distribution(df_raw: pd.DataFrame, figures_dir: Path) -> str:
    """Show why RAW blood pressure requires robust scaling inside pipelines."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=300)

    bp_long = np.concatenate(
        [df_raw["ap_hi"].to_numpy(dtype=float), df_raw["ap_lo"].to_numpy(dtype=float)]
    )
    axes[0].boxplot(
        [df_raw["ap_hi"].to_numpy(dtype=float), df_raw["ap_lo"].to_numpy(dtype=float)],
        tick_labels=["ap_hi", "ap_lo"],
        showfliers=True,
    )
    axes[0].set_yscale("symlog", linthresh=100)
    axes[0].set_ylabel("mmHg (symlog scale)")
    axes[0].set_title("RAW Blood Pressure: Extreme Outliers")

    for column in ("ap_hi", "ap_lo"):
        values = np.sort(df_raw[column].to_numpy(dtype=float))
        ecdf = np.arange(1, values.size + 1) / values.size
        axes[1].plot(values, ecdf * 100.0, linewidth=1.4, label=column)
    axes[1].set_xscale("symlog", linthresh=100)
    axes[1].set_xlabel("mmHg (symlog scale)")
    axes[1].set_ylabel("ECDF (%)")
    axes[1].set_title(
        f"RAW ECDF: std={float(np.std(bp_long)):.1f}, "
        f"p99(ap_hi)={float(df_raw['ap_hi'].quantile(0.99)):.0f}"
    )
    axes[1].legend(fontsize=8)
    return save_figure(fig, figures_dir / "p0_bp_outlier_distribution.png")
