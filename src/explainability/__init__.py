"""Model explainability: SHAP global attribution, grouped importance, stability."""

from __future__ import annotations

from src.explainability.shap_analysis import (
    ShapArtifacts,
    clinical_direction_sanity_check,
    compute_rank_stability,
    compute_shap_artifacts,
    compute_shap_summary,
    grouped_importance,
    jaccard_top_k,
)

__all__ = [
    "ShapArtifacts",
    "clinical_direction_sanity_check",
    "compute_rank_stability",
    "compute_shap_artifacts",
    "compute_shap_summary",
    "grouped_importance",
    "jaccard_top_k",
]
