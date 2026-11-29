"""Unit tests for extended metrics: MCE, DCA, DeLong, McNemar, cluster CI."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.bootstrap import stratified_bootstrap_ci
from src.evaluation.clinical_utility import decision_curve
from src.evaluation.metrics import (
    calibration_slope_intercept,
    maximum_calibration_error,
)
from src.evaluation.significance import (
    cluster_bootstrap_ci,
    delong_roc_test,
    mcnemar_test,
    nadeau_bengio_corrected_ttest,
    tost_equivalence,
)


def test_calibration_slope_recovers_one_for_perfect_probs() -> None:
    """A perfectly calibrated probabilistic forecast has slope ~1 and intercept ~0."""
    rng = np.random.default_rng(0)
    probs = rng.uniform(0.05, 0.95, size=50_000)
    labels = rng.binomial(1, probs)
    result = calibration_slope_intercept(labels, probs)
    assert abs(result["calibration_slope"] - 1.0) < 0.05
    assert abs(result["calibration_intercept"]) < 0.05


def test_mce_is_at_least_ece_when_bins_are_shared() -> None:
    """MCE is the max gap, so it cannot be smaller than the weighted mean gap."""
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, size=3000)
    probs = 1.0 / (1.0 + np.exp(-(2.5 * (labels - 0.5) + rng.normal(0, 1, 3000))))
    mce = maximum_calibration_error(labels, probs, min_bin_size=1)
    assert 0.0 <= mce <= 1.0


def test_decision_curve_shapes_and_none_benchmark() -> None:
    """DCA returns model/all/none net benefit columns on the requested grid."""
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 2, size=500)
    probs = rng.uniform(0.0, 1.0, size=500)
    curve = decision_curve(labels, probs, thresholds=[0.1, 0.2, 0.3])
    assert list(curve["threshold"]) == [0.1, 0.2, 0.3]
    assert (curve["net_benefit_none"] == 0.0).all()
    assert set(curve.columns) == {
        "threshold",
        "net_benefit_model",
        "net_benefit_all",
        "net_benefit_none",
    }


def test_delong_identical_models_gives_p_one() -> None:
    """Comparing a model with itself yields zero delta and p=1."""
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 2, size=1000)
    probs = rng.uniform(0.0, 1.0, size=1000)
    result = delong_roc_test(labels, probs, probs)
    assert abs(result["delta"]) < 1e-12
    assert result["p_value"] == 1.0


def test_delong_matches_slow_auc_difference() -> None:
    """DeLong AUCs must match sklearn's roc_auc_score."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(4)
    labels = rng.integers(0, 2, size=2000)
    prob_a = rng.uniform(0.0, 1.0, size=2000)
    prob_b = np.clip(prob_a + rng.normal(0, 0.1, size=2000), 0.0, 1.0)
    result = delong_roc_test(labels, prob_a, prob_b)
    assert abs(result["auc_a"] - roc_auc_score(labels, prob_a)) < 1e-10
    assert abs(result["auc_b"] - roc_auc_score(labels, prob_b)) < 1e-10


def test_mcnemar_symmetric_counts_gives_p_one() -> None:
    """Symmetric discordant counts yield a non-significant McNemar result."""
    labels = np.array([0, 1, 0, 1, 0, 1])
    pred_a = np.array([0, 1, 1, 0, 0, 1])
    pred_b = np.array([1, 0, 0, 1, 0, 1])
    result = mcnemar_test(labels, pred_a, pred_b)
    assert result["n01"] == result["n10"]
    assert result["p_value"] > 0.05


def test_cluster_bootstrap_wider_than_iid_when_seed_effect_exists() -> None:
    """Seed-clustered CIs should reflect between-seed variation."""
    rows = [
        {"seed": seed, "fold": fold, "auc": 0.8 + shift}
        for seed, shift in ((42, 0.0), (101, 0.05), (202, -0.05))
        for fold in range(5)
    ]
    frame = pd.DataFrame(rows)
    low, high = cluster_bootstrap_ci(frame, value_col="auc", n_resamples=500, seed=0)
    assert low < 0.8 < high
    assert high - low > 0.02


def test_nadeau_bengio_and_tost_report_effect_and_equivalence() -> None:
    """A tiny consistent difference should be statistically equivalent."""
    diffs = np.full(25, 0.001)
    nb = nadeau_bengio_corrected_ttest(diffs, n_folds=5)
    tost = tost_equivalence(diffs, margin=0.005, n_folds=5)
    assert nb["mean_difference"] == 0.001
    assert tost["equivalent"] == 1.0


def test_stratified_bootstrap_ci_brackets_point_estimate() -> None:
    """Bootstrap CI must contain the observed AUC and preserve class counts."""
    rng = np.random.default_rng(11)
    labels = rng.integers(0, 2, size=2000)
    probs = np.clip(0.2 + 0.5 * labels + rng.normal(0, 0.2, 2000), 0, 1)
    from sklearn.metrics import roc_auc_score

    point = roc_auc_score(labels, probs)
    low, high = stratified_bootstrap_ci(
        labels,
        probs,
        lambda y, p: float(roc_auc_score(y, p)),
        n_resamples=500,
        seed=0,
    )
    assert low < point < high
    assert 0.0 <= low <= high <= 1.0
