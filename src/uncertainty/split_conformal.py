"""Split conformal prediction public façade (backward-compatible import path)."""

from __future__ import annotations

from src.uncertainty.conformal import (
    calibrate_quantile,
    calibration_scores,
    conformal_predict_sets,
    conformal_predict_sets_per_row,
    evaluate_prediction_sets,
    normalize_prob_matrix,
    validate_class_indices,
)
from src.uncertainty.mapie_parity import cross_check_with_mapie

__all__ = [
    "calibrate_quantile",
    "calibration_scores",
    "conformal_predict_sets",
    "conformal_predict_sets_per_row",
    "cross_check_with_mapie",
    "evaluate_prediction_sets",
    "normalize_prob_matrix",
    "validate_class_indices",
]
