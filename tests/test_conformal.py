"""Unit tests for split conformal, Mondrian conformal, MAPIE & selective."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.uncertainty.mondrian import (
    class_conditional_lac_conformal,
    fit_mondrian_quantiles,
    mondrian_conformal,
)
from src.uncertainty.selective import (
    compute_aurc,
    compute_risk_coverage_curve,
    evaluate_selective_targets,
)
from src.uncertainty.split_conformal import (
    calibrate_quantile,
    conformal_predict_sets,
    cross_check_with_mapie,
    evaluate_prediction_sets,
)


def _calibrated_binary_sample(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw labels and probabilities whose LAC scores are ~Uniform(0, 1)."""
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, 2, size=n).astype(np.int64)
    true_prob = rng.uniform(0.0, 1.0, size=n)
    y_prob = np.empty((n, 2), dtype=np.float64)
    rows = np.arange(n)
    y_prob[rows, y_true] = true_prob
    y_prob[rows, 1 - y_true] = 1.0 - true_prob
    return y_true, y_prob


def test_lac_and_aps_marginal_coverage_near_nominal() -> None:
    """Both LAC and Romano APS achieve marginal coverage near 1 - alpha."""
    y_true, y_prob = _calibrated_binary_sample(4000, seed=7)
    split = 2000
    alpha = 0.1
    for method in ("LAC", "APS"):
        q_hat = calibrate_quantile(
            y_true[:split], y_prob[:split], method=method, alpha=alpha
        )
        prediction_sets = conformal_predict_sets(
            y_prob[split:], q_hat=q_hat, method=method
        )
        metrics = evaluate_prediction_sets(y_true[split:], prediction_sets)
        assert metrics["coverage"] >= (1.0 - alpha) - 0.03
        assert metrics["empty_rate"] == 0.0


def test_aps_never_empty_on_confident_predictions() -> None:
    """High-confidence predictions must yield singleton sets, never empty sets."""
    y_cal = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    p_cal = np.array([[0.85, 0.15], [0.2, 0.8]] * 5, dtype=np.float64)
    q_hat = calibrate_quantile(y_cal, p_cal, method="APS", alpha=0.1)

    confident_test = np.array([[0.99, 0.01], [0.01, 0.99]], dtype=np.float64)
    sets = conformal_predict_sets(confident_test, q_hat=q_hat, method="APS")
    assert sets == [{0}, {1}]


def test_mondrian_conformal_handles_unequal_cal_and_test_sizes() -> None:
    """Regression test: Mondrian conformal must work when n_cal != n_test."""
    y_all, p_all = _calibrated_binary_sample(1500, seed=19)
    rng = np.random.default_rng(19)
    groups = rng.integers(0, 3, size=1500, dtype=np.int64)

    n_cal = 600
    res = mondrian_conformal(
        y_cal=y_all[:n_cal],
        y_prob_cal=p_all[:n_cal],
        groups_cal=groups[:n_cal],
        y_test=y_all[n_cal:],
        y_prob_test=p_all[n_cal:],
        groups_test=groups[n_cal:],
        method="LAC",
        alpha=0.1,
    )
    assert len(res["prediction_sets"]) == 1500 - n_cal
    assert abs(res["metrics"]["coverage"] - 0.9) < 0.05
    assert set(res["per_group_metrics"]) == {"0", "1", "2"}


def test_mapie_cross_check_parity() -> None:
    """Verify from-scratch LAC and APS match MAPIE 1.6.0 on split conformal."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(1200, 4))
    logits = 1.5 * X[:, 0] - 0.8 * X[:, 1]
    y = (rng.uniform(0, 1, size=1200) < (1.0 / (1.0 + np.exp(-logits)))).astype(
        np.int64
    )
    clf = LogisticRegression().fit(X[:400], y[:400])

    lac_parity = cross_check_with_mapie(
        clf, X[400:800], y[400:800], X[800:], y[800:], method="LAC", alpha=0.1
    )
    assert lac_parity["q_hat_abs_diff"] < 1e-6
    assert lac_parity["exact_set_agreement"] > 0.99

    # MAPIE 1.6.0 supports APS on multiclass targets; verify APS parity on 3 classes.
    y_multi = np.digitize(logits + rng.normal(0.0, 0.5, size=1200), [-0.4, 0.4])
    clf_multi = LogisticRegression().fit(X[:400], y_multi[:400])
    aps_parity = cross_check_with_mapie(
        clf_multi,
        X[400:800],
        y_multi[400:800],
        X[800:],
        y_multi[800:],
        method="APS",
        alpha=0.1,
    )
    assert aps_parity["coverage_abs_diff"] < 0.05
    assert aps_parity["mean_set_size_abs_diff"] < 0.1


def test_selective_prediction_risk_coverage_monotonicity() -> None:
    """Lowering coverage on ranked scores yields lower risk in confident slice."""
    rng = np.random.default_rng(5)
    z = rng.normal(0.0, 1.5, size=1000)
    p = 1.0 / (1.0 + np.exp(-z))
    y = (rng.uniform(0, 1, size=1000) < p).astype(np.int64)

    curve = compute_risk_coverage_curve(y, p, coverages=[0.2, 0.5, 1.0])
    assert curve.loc[0, "risk"] < curve.loc[2, "risk"]
    aurc = compute_aurc(curve)
    assert 0.0 < aurc < 0.5

    targets = evaluate_selective_targets(y, p, risk_targets=[0.10, 0.20])
    assert targets[0]["achievable_coverage"] <= targets[1]["achievable_coverage"]


def test_mondrian_falls_back_when_group_too_small() -> None:
    """Small groups fall back to the marginal quantile and are flagged."""
    y_true, y_prob = _calibrated_binary_sample(400, seed=23)
    groups = np.zeros(400, dtype=np.int64)
    groups[:20] = 1

    quantiles = fit_mondrian_quantiles(
        y_cal=y_true,
        y_prob_cal=y_prob,
        groups_cal=groups,
        method="LAC",
        alpha=0.1,
        min_group_size=50,
    )
    assert quantiles.status[1] == "fallback_marginal"
    assert quantiles.per_group_q[1] == quantiles.marginal_q
    assert quantiles.n_cal_group[1] == 20


def test_mondrian_fallback_error_mode_raises() -> None:
    """``fallback='error'`` surfaces too-small groups instead of hiding them."""
    y_true, y_prob = _calibrated_binary_sample(400, seed=24)
    groups = np.zeros(400, dtype=np.int64)
    groups[:20] = 1
    with pytest.raises(ValueError, match="min_group_size"):
        fit_mondrian_quantiles(
            y_cal=y_true,
            y_prob_cal=y_prob,
            groups_cal=groups,
            method="LAC",
            alpha=0.1,
            min_group_size=50,
            fallback="error",
        )


def test_label_conditional_lac_uses_candidate_class_quantiles() -> None:
    """Test labels must not select one quantile for every class in the set."""
    y_cal = np.array([0] * 4 + [1] * 4, dtype=np.int64)
    prob_cal = np.array(
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.7, 0.3],
            [0.6, 0.4],
            [0.9, 0.1],
            [0.8, 0.2],
            [0.7, 0.3],
            [0.6, 0.4],
        ],
        dtype=np.float64,
    )
    result = class_conditional_lac_conformal(
        y_cal=y_cal,
        y_prob_cal=prob_cal,
        y_test=np.array([1]),
        y_prob_test=np.array([[0.4, 0.6]]),
        alpha=0.25,
    )
    assert result["per_group_q_hat"][0] == pytest.approx(0.4)
    assert result["per_group_q_hat"][1] == pytest.approx(0.9)
    assert result["prediction_sets"] == [{1}]
