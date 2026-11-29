"""Reporting utilities: Data Card, Model Card, LaTeX/CSV tables, and 300-dpi plots."""

from __future__ import annotations

from src.reporting.data_card import format_dataframe_markdown, render_data_card
from src.reporting.figures import (
    plot_p0_bp_outlier_distribution,
    plot_p0_eda_figures,
    plot_p1_model_comparison,
    plot_p2_pitfall_inflation,
    plot_p3_dca,
    plot_p3_reliability_diagrams,
    plot_p3_subgroup_reliability,
    plot_p4_conformal_and_selective,
    plot_p5_c3_ablations,
    plot_p6_subgroup_fairness,
    plot_p7_permutation_importance,
    plot_p7_shap_beeswarm,
    plot_p7_shap_dependence,
    plot_p7_shap_importance,
    plot_p7_shap_waterfall,
)
from src.reporting.manifest import (
    build_run_manifest,
    collect_file_hashes,
    sha256_file,
    verify_results_manifest,
)
from src.reporting.model_card import render_model_card
from src.reporting.tables import dataframe_to_latex, save_paper_table

__all__ = [
    "build_run_manifest",
    "collect_file_hashes",
    "dataframe_to_latex",
    "format_dataframe_markdown",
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
    "render_data_card",
    "render_model_card",
    "save_paper_table",
    "sha256_file",
    "verify_results_manifest",
]
