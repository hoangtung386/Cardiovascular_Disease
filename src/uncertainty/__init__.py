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
from src.uncertainty.conformal import (
    calibrate_quantile,
    calibration_scores,
    conformal_predict_sets,
    conformal_predict_sets_per_row,
    evaluate_prediction_sets,
    normalize_prob_matrix,
)
from src.uncertainty.mapie_parity import cross_check_with_mapie
from src.uncertainty.mondrian import (
    MondrianQuantiles,
    fit_mondrian_quantiles,
    mondrian_conformal,
    predict_mondrian_sets,
)
from src.uncertainty.selective import (
    compute_aurc,
    compute_confidence_scores,
    compute_risk_coverage_curve,
    evaluate_selective_targets,
    evaluate_singleton_selective,
    risk_at_fixed_coverage,
)

__all__ = [
    "BetaCalibrator",
    "Calibrator",
    "IsotonicCalibrator",
    "MondrianQuantiles",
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
    "evaluate_singleton_selective",
    "fit_mondrian_quantiles",
    "mondrian_conformal",
    "normalize_prob_matrix",
    "predict_mondrian_sets",
    "risk_at_fixed_coverage",
]
