"""Unit tests for post-hoc probability calibration methods (Phase P3)."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import expected_calibration_error
from src.uncertainty.calibration import (
    BetaCalibrator,
    IsotonicCalibrator,
    PlattCalibrator,
    TemperatureCalibrator,
    build_calibrator,
)


def _miscalibrated_sample(
    n: int = 800, seed: int = 13
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 1.2, size=n)
    true_prob = 1.0 / (1.0 + np.exp(-logits))
    y_true = (rng.uniform(0.0, 1.0, size=n) < true_prob).astype(np.int64)
    # Overconfident miscalibrated predictions (temperature too sharp + bias).
    overconf = 1.0 / (1.0 + np.exp(-(2.5 * logits + 0.6)))
    return y_true, overconf


def test_calibrators_require_fit_before_predict() -> None:
    """All four calibrators must raise RuntimeError if predict_proba precedes fit."""
    probs = np.array([0.2, 0.8])
    for name in ("platt", "isotonic", "temperature", "beta"):
        cal = build_calibrator(name)
        with pytest.raises(RuntimeError, match="must be fitted"):
            cal.predict_proba(probs)


def test_all_calibrators_reduce_ece_and_stay_bounded() -> None:
    """Fitted calibrators output probabilities in [0, 1] and improve calibration."""
    y_true, y_prob = _miscalibrated_sample(1000, seed=17)
    y_cal, y_eval = y_true[:500], y_true[500:]
    p_cal, p_eval = y_prob[:500], y_prob[500:]

    raw_ece = expected_calibration_error(y_eval, p_eval)
    for cls in (
        PlattCalibrator,
        IsotonicCalibrator,
        TemperatureCalibrator,
        BetaCalibrator,
    ):
        cal = cls().fit(y_cal, p_cal)
        calibrated = cal.predict_proba(p_eval)
        assert calibrated.shape == p_eval.shape
        assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))
        assert expected_calibration_error(y_eval, calibrated) < raw_ece


def test_beta_calibrator_enforces_non_negative_shape_params() -> None:
    """BetaCalibrator enforces a >= 0 and b >= 0 per Kull et al. (2017)."""
    y_true, y_prob = _miscalibrated_sample(400, seed=21)
    beta = BetaCalibrator().fit(y_true, y_prob)
    assert beta.params is not None
    assert beta.params[0] >= 0.0
    assert beta.params[1] >= 0.0
