"""Phase P4 selective risk-coverage and Mondrian coverage figures."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from src.reporting.figures._style import save_figure

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

__all__ = ["plot_p4_conformal_and_selective"]


def plot_p4_conformal_and_selective(
    risk_cov_df: pd.DataFrame,
    mondrian_df: pd.DataFrame,
    figures_dir: Path,
) -> list[str]:
    """Plot selective risk-coverage curve and Mondrian group coverage bars."""
    generated: list[str] = []

    fig1, ax1 = plt.subplots(figsize=(6.5, 4.5), dpi=300)
    if risk_cov_df.empty:
        ax1.text(0.5, 0.5, "No risk-coverage data", ha="center", va="center")
    elif "method" in risk_cov_df.columns:
        for method, group in risk_cov_df.groupby("method", sort=False):
            ordered = group.sort_values("coverage")
            ax1.plot(
                ordered["coverage"],
                ordered["risk"],
                marker="o",
                linewidth=1.6,
                markersize=3,
                label=str(method),
            )
        ax1.legend(fontsize=8)
    else:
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
    generated.append(save_figure(fig1, figures_dir / "p4_risk_coverage_curve.png"))

    if not mondrian_df.empty:
        fig2, ax2 = plt.subplots(figsize=(8.8, 4.6), dpi=300)
        min_cov = mondrian_df["target_coverage"].min()
        sub = mondrian_df[mondrian_df["target_coverage"] == min_cov]
        grouped = (
            sub.groupby(["group_axis", "group_value"], as_index=False)[
                ["split_coverage", "mondrian_coverage"]
            ]
            .mean()
            .reset_index(drop=True)
        )
        x = np.arange(len(grouped))
        ax2.bar(
            x - 0.18, grouped["split_coverage"], width=0.35, label="Split (Marginal)"
        )
        ax2.bar(
            x + 0.18,
            grouped["mondrian_coverage"],
            width=0.35,
            label="Mondrian",
        )
        ax2.axhline(
            float(min_cov), color="red", linestyle="--", linewidth=1.0, label="Target"
        )
        ax2.set_xticks(x)
        tick_labels = [
            f"{a}:{v}"
            for a, v in zip(grouped["group_axis"], grouped["group_value"], strict=True)
        ]
        ax2.set_xticklabels(tick_labels, rotation=25, ha="right", fontsize=8)
        ax2.set_ylim(
            max(
                0.0,
                float(grouped[["split_coverage", "mondrian_coverage"]].min().min())
                - 0.05,
            ),
            1.02,
        )
        ax2.set_ylabel("Empirical Coverage")
        ax2.set_title("Phase P4: Group Coverage — Split vs. Mondrian")
        ax2.legend(fontsize=8)
        generated.append(
            save_figure(fig2, figures_dir / "p4_mondrian_group_coverage.png")
        )

    return generated
