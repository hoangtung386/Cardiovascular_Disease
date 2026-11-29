"""Uncertainty quantification: calibration, split/Mondrian conformal, selective."""

from __future__ import annotations

from src.uncertainty.calibration import (
    BetaCalibrator,
    Calibrator,
    IsotonicCalibrator,
    PlattCalibrator,
    TemperatureCalibrator,
    build_calibrator,
)
from src.uncertainty.mondrian import (
    fit_mondrian_quantiles,
    mondrian_conformal,
    predict_mondrian_sets,
)
from src.uncertainty.selective import (
    compute_aurc,
    compute_confidence_scores,
    compute_risk_coverage_curve,
    evaluate_selective_targets,
)
from src.uncertainty.split_conformal import (
    calibrate_quantile,
    calibration_scores,
    conformal_predict_sets,
    conformal_predict_sets_per_row,
    cross_check_with_mapie,
    evaluate_prediction_sets,
)

__all__ = [
    "BetaCalibrator",
    "Calibrator",
    "IsotonicCalibrator",
    "PlattCalibrator",
    "TemperatureCalibrator",
    "build_calibrator",
    "calibrate_quantile",
    "calibration_scores",
    "compute_aurc",
    "compute_confidence_scores",
    "compute_risk_coverage_curve",
    "conformal_predict_sets",
    "conformal_predict_sets_per_row",
    "cross_check_with_mapie",
    "evaluate_prediction_sets",
    "evaluate_selective_targets",
    "fit_mondrian_quantiles",
    "mondrian_conformal",
    "predict_mondrian_sets",
]
