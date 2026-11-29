"""300-dpi publication figures, split by phase for maintainability."""

from __future__ import annotations

from src.reporting.figures.calibration import (
    plot_p3_dca,
    plot_p3_reliability_diagrams,
    plot_p3_subgroup_reliability,
)
from src.reporting.figures.comparison import (
    plot_p1_model_comparison,
    plot_p2_pitfall_inflation,
    plot_p5_c3_ablations,
    plot_p6_subgroup_fairness,
)
from src.reporting.figures.conformal import plot_p4_conformal_and_selective
from src.reporting.figures.explainability import (
    plot_p7_permutation_importance,
    plot_p7_shap_beeswarm,
    plot_p7_shap_dependence,
    plot_p7_shap_importance,
    plot_p7_shap_waterfall,
)
from src.reporting.figures.p0 import (
    plot_p0_bp_outlier_distribution,
    plot_p0_eda_figures,
)

__all__ = [
    "plot_p0_bp_outlier_distribution",
    "plot_p0_eda_figures",
    "plot_p1_model_comparison",
    "plot_p2_pitfall_inflation",
    "plot_p3_dca",
    "plot_p3_reliability_diagrams",
    "plot_p3_subgroup_reliability",
    "plot_p4_conformal_and_selective",
    "plot_p5_c3_ablations",
    "plot_p6_subgroup_fairness",
    "plot_p7_permutation_importance",
    "plot_p7_shap_beeswarm",
    "plot_p7_shap_dependence",
    "plot_p7_shap_importance",
    "plot_p7_shap_waterfall",
]
