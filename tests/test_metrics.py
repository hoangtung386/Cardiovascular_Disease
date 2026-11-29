"""Unit tests for evaluation metrics, significance tests, and subgroup gaps."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    compute_classification_metrics,
    expected_calibration_error,
)
from src.evaluation.significance import (
    bootstrap_confidence_interval,
    nadeau_bengio_corrected_ttest,
    wilcoxon_signed_rank_test,
)
from src.evaluation.subgroups import compute_fairness_gaps, compute_subgroup_metrics


def test_ece_is_zero_for_perfect_calibration() -> None:
    """A perfectly calibrated 0/1 probability vector has zero ECE."""
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=500).astype(np.int64)
    y_prob = y_true.astype(np.float64)
    assert expected_calibration_error(y_true, y_prob) < 1e-9


def test_ece_detects_miscalibration() -> None:
    """Inverted over-confident probabilities yield ECE near 0.98."""
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, size=1000).astype(np.int64)
    y_prob = np.where(y_true == 1, 0.01, 0.99)
    assert expected_calibration_error(y_true, y_prob) > 0.9


def test_classification_metrics_keys_and_range() -> None:
    """Metric suite returns the full key set with probabilities in range."""
    rng = np.random.default_rng(2)
    y_true = rng.integers(0, 2, size=800).astype(np.int64)
    y_prob = rng.uniform(0.05, 0.95, size=800)
    metrics = compute_classification_metrics(y_true, y_prob)
    expected_keys = {
        "auc",
        "accuracy",
        "f1",
        "sensitivity",
        "specificity",
        "brier",
        "log_loss",
        "ece",
        "mce",
        "calibration_slope",
        "calibration_intercept",
        "prevalence",
        "n_events",
    }
    assert set(metrics) == expected_keys
    assert 0.0 <= metrics["auc"] <= 1.0
    assert 0.0 <= metrics["brier"] <= 1.0


def test_significance_tests_and_bootstrap_ci() -> None:
    """Verify Nadeau-Bengio t-test, Wilcoxon, and bootstrap CI behave as expected."""
    diffs = np.array([0.02, 0.025, 0.018, 0.022, 0.021, 0.019, 0.024, 0.020])
    nb = nadeau_bengio_corrected_ttest(diffs, test_ratio=0.2)
    assert nb["mean_difference"] > 0.015
    assert nb["t_stat"] > 0.0
    assert 0.0 <= nb["p_value"] < 0.05

    wx = wilcoxon_signed_rank_test(diffs)
    assert wx["p_value"] < 0.05

    low, high = bootstrap_confidence_interval(diffs, seed=42)
    assert low < nb["mean_difference"] < high


def test_subgroup_metrics_and_fairness_gaps() -> None:
    """Verify subgroup metric computation and equalized-odds gap summarization."""
    rng = np.random.default_rng(9)
    n = 200
    y_true = rng.integers(0, 2, size=n, dtype=np.int64)
    y_prob = rng.uniform(0.1, 0.9, size=n)
    sub_df = pd.DataFrame(
        {
            "sex": rng.choice(["gender_1_F", "gender_2_M"], size=n),
            "age_band": rng.choice(["<45", "55+"], size=n),
        }
    )
    metrics_df = compute_subgroup_metrics(
        y_true, y_prob, sub_df, group_columns=("sex", "age_band")
    )
    gaps_df = compute_fairness_gaps(metrics_df)
    assert set(gaps_df["group_axis"]) == {"sex", "age_band"}
    assert (gaps_df["equalized_odds_max_gap"] >= 0.0).all()
