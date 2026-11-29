"""Evaluation metrics public façade (backward-compatible import path)."""

from __future__ import annotations

from src.evaluation.bootstrap import stratified_bootstrap_ci
from src.evaluation.calibration_metrics import (
    calibration_slope_intercept,
    expected_calibration_error,
    maximum_calibration_error,
    reliability_diagram_data,
)
from src.evaluation.classification import compute_classification_metrics
from src.evaluation.clinical_utility import decision_curve
from src.evaluation.summary import summarize_repeated_cv_metrics

__all__ = [
    "calibration_slope_intercept",
    "compute_classification_metrics",
    "decision_curve",
    "expected_calibration_error",
    "maximum_calibration_error",
    "reliability_diagram_data",
    "stratified_bootstrap_ci",
    "summarize_repeated_cv_metrics",
]
