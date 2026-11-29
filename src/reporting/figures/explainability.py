"""Phase P7 SHAP global, beeswarm, dependence, and waterfall figures."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np

from src.reporting.figures._style import save_figure

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pandas as pd

    from src.explainability.shap_analysis import ShapArtifacts

__all__ = [
    "plot_p7_permutation_importance",
    "plot_p7_shap_beeswarm",
    "plot_p7_shap_dependence",
    "plot_p7_shap_importance",
    "plot_p7_shap_waterfall",
]


def plot_p7_shap_importance(shap_summary_df: pd.DataFrame, figures_dir: Path) -> str:
    """Plot top-15 global mean(|SHAP|) feature attributions."""
    top = shap_summary_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=300)
    colors = ["#d95f02" if r > 0 else "#2b5c8f" for r in top["direction_spearman_r"]]
    ax.barh(top["feature"], top["mean_abs_shap"], color=colors)
    ax.set_title("Phase P7: Global SHAP Importance (Orange=Positive, Blue=Negative)")
    ax.set_xlabel("mean(|SHAP value|)")
    return save_figure(fig, figures_dir / "p7_shap_global_importance.png")


def plot_p7_permutation_importance(
    importance_df: pd.DataFrame, figures_dir: Path
) -> str:
    """Plot model-agnostic permutation importance on raw clinical features."""
    top = importance_df.sort_values("importance_mean", ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=300)
    ax.barh(
        top["feature"],
        top["importance_mean"],
        xerr=top["importance_std"],
        color="#2b5c8f",
        alpha=0.85,
    )
    ax.set_title("Phase P7: Permutation Importance (ROC-AUC drop)")
    ax.set_xlabel("Mean ROC-AUC decrease")
    return save_figure(fig, figures_dir / "p7_permutation_importance.png")


def _explanation(artifacts: ShapArtifacts) -> Any:
    import shap

    return shap.Explanation(
        values=artifacts.shap_matrix,
        base_values=np.full(artifacts.shap_matrix.shape[0], artifacts.base_value),
        data=artifacts.x_transformed,
        feature_names=list(artifacts.feature_names),
    )


def plot_p7_shap_beeswarm(
    artifacts: ShapArtifacts,
    figures_dir: Path,
    *,
    max_display: int = 15,
) -> str:
    """Plot a SHAP beeswarm summary with clinical direction encoded by colour."""
    import shap

    explanation = _explanation(artifacts)
    shap.summary_plot(explanation, show=False, max_display=max_display)
    fig = plt.gcf()
    fig.set_size_inches(8.5, 5.8)
    return save_figure(fig, figures_dir / "p7_shap_beeswarm.png")


def plot_p7_shap_dependence(
    artifacts: ShapArtifacts,
    features: Sequence[str],
    figures_dir: Path,
) -> list[str]:
    """Plot SHAP dependence for each requested feature present in the model."""
    import shap

    explanation = _explanation(artifacts)
    available = [name for name in features if name in artifacts.feature_names]
    generated: list[str] = []
    for feature in available:
        shap.plots.scatter(explanation[:, feature], show=False)
        fig = plt.gcf()
        fig.set_size_inches(5.4, 4.4)
        generated.append(
            save_figure(fig, figures_dir / f"p7_shap_dependence_{feature}.png")
        )
    return generated


def plot_p7_shap_waterfall(
    artifacts: ShapArtifacts,
    case_indices: Sequence[int],
    figures_dir: Path,
    *,
    labels: Sequence[str] | None = None,
) -> list[str]:
    """Plot individual SHAP waterfall explanations for selected cases."""
    import shap

    explanation = _explanation(artifacts)
    generated: list[str] = []
    for position, index in enumerate(case_indices):
        if index < 0 or index >= artifacts.shap_matrix.shape[0]:
            continue
        label = (
            labels[position]
            if labels is not None and position < len(labels)
            else f"case_{index}"
        )
        shap.plots.waterfall(explanation[int(index)], show=False)
        fig = plt.gcf()
        fig.set_size_inches(7.5, 5.0)
        generated.append(
            save_figure(fig, figures_dir / f"p7_shap_waterfall_{label}.png")
        )
    return generated
