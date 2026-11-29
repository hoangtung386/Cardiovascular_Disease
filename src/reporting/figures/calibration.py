"""Phase P3 calibration, decision-curve, and subgroup reliability figures."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt

from src.reporting.figures._style import save_figure

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd
    from matplotlib.axes import Axes

__all__ = [
    "plot_p3_dca",
    "plot_p3_reliability_diagrams",
    "plot_p3_subgroup_reliability",
]

ReliabilityCurve = list[tuple[float, float, int]]


def _draw_reliability(ax: Axes, points: ReliabilityCurve, label: str) -> None:
    if not points:
        return
    ax.plot(
        [point[0] for point in points],
        [point[1] for point in points],
        marker="o",
        linewidth=1.6,
        markersize=4,
        label=label,
    )


def plot_p3_reliability_diagrams(
    curves: dict[str, ReliabilityCurve],
    figures_dir: Path,
) -> str:
    """Plot 300-dpi reliability diagram comparing uncalibrated vs. calibrated curves."""
    fig, ax = plt.subplots(figsize=(6.2, 5.5), dpi=300)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect calibration")
    for label, points in curves.items():
        _draw_reliability(ax, points, label)
    ax.set_title("Phase P3: Reliability Diagrams (Adaptive Bins)")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Positive Rate")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize=8)
    return save_figure(fig, figures_dir / "p3_reliability_diagrams.png")


def plot_p3_dca(dca_df: pd.DataFrame, figures_dir: Path) -> str:
    """Plot decision-curve analysis per calibrator against treat-all / treat-none."""
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=300)
    if dca_df.empty:
        ax.text(0.5, 0.5, "No DCA data", ha="center", va="center")
    else:
        for calibrator, group in dca_df.groupby("calibrator", sort=False):
            ordered = group.sort_values("threshold")
            ax.plot(
                ordered["threshold"],
                ordered["net_benefit_model"],
                linewidth=1.8,
                label=f"Model ({calibrator})",
            )
        first = dca_df.sort_values("threshold").iloc[0]
        ordered_all = dca_df[dca_df["calibrator"] == first["calibrator"]].sort_values(
            "threshold"
        )
        ax.plot(
            ordered_all["threshold"],
            ordered_all["net_benefit_all"],
            color="black",
            linestyle=":",
            linewidth=1.2,
            label="Treat all",
        )
        ax.axhline(0.0, color="grey", linestyle="--", linewidth=1.0, label="Treat none")
    ax.set_title("Phase P3: Decision Curve Analysis")
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.legend(fontsize=8)
    return save_figure(fig, figures_dir / "p3_decision_curve.png")


def plot_p3_subgroup_reliability(
    curves_by_axis: dict[str, dict[str, ReliabilityCurve]],
    figures_dir: Path,
) -> str:
    """Plot reliability curves per subgroup for the primary calibrated model."""
    axes_order = ["sex", "age_band", "bp_group"]
    present = [axis for axis in axes_order if axis in curves_by_axis]
    if not present:
        fig, ax = plt.subplots(figsize=(5.0, 4.0), dpi=300)
        ax.text(0.5, 0.5, "No subgroup reliability data", ha="center", va="center")
        return save_figure(fig, figures_dir / "p3_subgroup_reliability.png")

    fig, axes = plt.subplots(
        1, len(present), figsize=(4.6 * len(present), 4.4), dpi=300, squeeze=False
    )
    for ax, axis in zip(axes[0], present, strict=True):
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.9)
        for group, points in curves_by_axis[axis].items():
            _draw_reliability(ax, points, group)
        ax.set_title(f"Reliability by {axis}")
        ax.set_xlabel("Predicted probability")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("Empirical positive rate")
    return save_figure(fig, figures_dir / "p3_subgroup_reliability.png")
