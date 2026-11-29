"""Paired significance tests for repeated-CV model comparison (integrity rule)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import stats

if TYPE_CHECKING:
    from numpy.typing import NDArray


def nadeau_bengio_corrected_ttest(
    score_differences: NDArray[np.float64],
    *,
    test_ratio: float = 0.2,
) -> dict[str, float]:
    """Nadeau-Bengio corrected resampled t-test on paired score differences.

    The correction inflates the variance of the mean difference by the factor
    ``1/n + n_test/n_train`` to account for the dependence between overlapping
    test folds in repeated cross-validation.
    """
    diffs = np.asarray(score_differences, dtype=np.float64)
    n = diffs.size
    if n < 2:
        return {"mean_difference": float(diffs.mean()), "t_stat": 0.0, "p_value": 1.0}

    mean_diff = float(diffs.mean())
    sample_var = float(diffs.var(ddof=1))
    correction = 1.0 / n + test_ratio / (1.0 - test_ratio)
    standard_error = np.sqrt(correction * sample_var)
    if standard_error == 0.0:
        return {"mean_difference": mean_diff, "t_stat": 0.0, "p_value": 1.0}

    t_stat = mean_diff / standard_error
    degrees_of_freedom = n - 1
    p_value = 2.0 * float(stats.t.sf(abs(t_stat), degrees_of_freedom))
    return {
        "mean_difference": mean_diff,
        "t_stat": float(t_stat),
        "p_value": p_value,
    }


def wilcoxon_signed_rank_test(
    score_differences: NDArray[np.float64],
) -> dict[str, float]:
    """Wilcoxon signed-rank test on paired score differences (non-parametric)."""
    diffs = np.asarray(score_differences, dtype=np.float64)
    nonzero = diffs[diffs != 0.0]
    if nonzero.size == 0:
        return {"statistic": 0.0, "p_value": 1.0}
    statistic, p_value = stats.wilcoxon(nonzero, zero_method="wilcox")
    return {"statistic": float(statistic), "p_value": float(p_value)}


def bootstrap_confidence_interval(
    values: NDArray[np.float64],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of ``values``."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_resamples, arr.size))].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(means, [alpha, 1.0 - alpha])
    return (float(lower), float(upper))
