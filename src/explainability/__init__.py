"""Model explainability: SHAP global attribution, stability, and direction checks."""

from __future__ import annotations

from src.explainability.shap_analysis import (
    clinical_direction_sanity_check,
    compute_rank_stability,
    compute_shap_summary,
)

__all__ = [
    "clinical_direction_sanity_check",
    "compute_rank_stability",
    "compute_shap_summary",
]
