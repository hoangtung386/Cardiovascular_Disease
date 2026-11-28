"""300-dpi matplotlib plotting routines for Phase P0 EDA and audit."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import matplotlib.pyplot as plt

from src.features.engineering import assign_subgroup_labels

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

mpl.use("Agg")


def plot_p0_eda_figures(
    df_clean: pd.DataFrame,
    anomaly_summary: dict[str, Any],
    figures_dir: Path,
) -> list[str]:
    """Generate 300-dpi P0 EDA and anomaly audit figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    bp_breakdown = anomaly_summary["ap_hi_lt_ap_lo_breakdown"]
    labels = [
        "ap_lo >= 1000\n(extra zero)",
        "ap_hi in [1,25]\n(missing zero)",
        "Plausible swap\n(SBP < DBP)",
        "Negative/Zero\nBP",
    ]
    counts = [
        bp_breakdown["ap_lo_ge_1000_extra_zero_typo"],
        bp_breakdown["ap_hi_1_to_25_missing_zero_typo"],
        bp_breakdown["plausible_swapped_bp"],
        bp_breakdown["negative_or_zero_bp"],
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
    axes[0].bar(labels, counts, color=["#2b5c8f", "#d95f02", "#7570b3", "#e7298a"])
    axes[0].set_title("Decomposition of ap_hi < ap_lo Rows (n=1,234)")
    axes[0].set_ylabel("Row count")
    for idx, val in enumerate(counts):
        axes[0].text(idx, val + 15, str(val), ha="center", fontsize=9)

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
    plt.tight_layout()
    fig1_path = figures_dir / "p0_bp_anomalies_and_clean_scatter.png"
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)
    generated.append(str(fig1_path))

    subgroups = assign_subgroup_labels(df_clean)
    merged = df_clean.assign(
        age_band=subgroups["age_band"],
        bp_group=subgroups["bp_group"],
    )

    fig2, axes2 = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)
    age_prev = (
        merged.groupby("age_band")["cardio"].mean().reindex(["<45", "45-54", "55+"])
    )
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
    plt.tight_layout()
    fig2_path = figures_dir / "p0_prevalence_by_subgroup.png"
    fig2.savefig(fig2_path, dpi=300)
    plt.close(fig2)
    generated.append(str(fig2_path))

    return generated
