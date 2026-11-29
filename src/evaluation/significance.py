"""Paired significance tests and confidence intervals for model comparison."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import stats

from src.core.types import ensure_binary_labels, to_positive_probs

if TYPE_CHECKING:
    import pandas as pd
    from numpy.typing import ArrayLike, NDArray

__all__ = [
    "bootstrap_confidence_interval",
    "cluster_bootstrap_ci",
    "delong_roc_test",
    "mcnemar_test",
    "nadeau_bengio_corrected_ttest",
    "tost_equivalence",
    "wilcoxon_signed_rank_test",
]


def _corrected_standard_error(
    differences: NDArray[np.float64],
    *,
    n_folds: int,
    test_ratio: float | None,
) -> tuple[float, float, float]:
    mean_diff = float(differences.mean())
    sample_var = float(differences.var(ddof=1))
    ratio = (1.0 / n_folds) if test_ratio is None else float(test_ratio)
    correction = 1.0 / differences.size + ratio / (1.0 - ratio)
    standard_error = float(np.sqrt(correction * sample_var))
    return mean_diff, standard_error, ratio


def nadeau_bengio_corrected_ttest(
    score_differences: NDArray[np.float64],
    *,
    n_folds: int = 5,
    test_ratio: float | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Nadeau-Bengio corrected resampled t-test on paired score differences.

    The correction inflates the variance of the mean difference by
    ``1/n + n_test/n_train`` to account for dependence between overlapping test
    folds in repeated cross-validation. ``test_ratio`` defaults to ``1/n_folds``.
    """
    diffs = np.asarray(score_differences, dtype=np.float64)
    n_diffs = diffs.size
    if n_diffs < 2:
        return {
            "mean_difference": float(diffs.mean()) if n_diffs else float("nan"),
            "t_stat": 0.0,
            "p_value": 1.0,
            "mean_difference_ci_low": float("nan"),
            "mean_difference_ci_high": float("nan"),
            "n_folds": float(n_folds),
        }

    mean_diff, standard_error, ratio = _corrected_standard_error(
        diffs, n_folds=n_folds, test_ratio=test_ratio
    )
    ci_low, ci_high = bootstrap_confidence_interval(
        diffs, n_resamples=n_bootstrap, seed=seed
    )
    if standard_error == 0.0:
        return {
            "mean_difference": mean_diff,
            "t_stat": 0.0,
            "p_value": 1.0,
            "mean_difference_ci_low": ci_low,
            "mean_difference_ci_high": ci_high,
            "n_folds": float(n_folds),
        }

    t_stat = mean_diff / standard_error
    p_value = 2.0 * float(stats.t.sf(abs(t_stat), df=n_diffs - 1))
    return {
        "mean_difference": mean_diff,
        "t_stat": float(t_stat),
        "p_value": p_value,
        "mean_difference_ci_low": ci_low,
        "mean_difference_ci_high": ci_high,
        "n_folds": float(n_folds),
        "test_ratio": float(ratio),
    }


def tost_equivalence(
    score_differences: NDArray[np.float64],
    *,
    margin: float = 0.005,
    n_folds: int = 5,
    test_ratio: float | None = None,
) -> dict[str, float]:
    """Two one-sided tests (TOST) for practical equivalence of paired scores.

    ``equivalent=True`` only when the 90% TOST interval lies inside
    ``[-margin, +margin]`` at ``alpha=0.05`` (i.e. ``p_tost < 0.05``).
    """
    diffs = np.asarray(score_differences, dtype=np.float64)
    if diffs.size < 2:
        return {"p_tost": 1.0, "equivalent": 0.0, "margin": float(margin)}
    mean_diff, standard_error, _ = _corrected_standard_error(
        diffs, n_folds=n_folds, test_ratio=test_ratio
    )
    if standard_error == 0.0:
        return {
            "p_tost": 0.0 if abs(mean_diff) < margin else 1.0,
            "equivalent": float(abs(mean_diff) < margin),
            "margin": float(margin),
        }
    df = diffs.size - 1
    p_lower = float(stats.t.sf((mean_diff + margin) / standard_error, df))
    p_upper = float(stats.t.cdf((mean_diff - margin) / standard_error, df))
    p_tost = max(p_lower, p_upper)
    return {
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": p_tost,
        "equivalent": float(p_tost < 0.05),
        "margin": float(margin),
        "mean_difference": mean_diff,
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
    indices = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(means, [alpha, 1.0 - alpha])
    return (float(lower), float(upper))


def cluster_bootstrap_ci(
    df: pd.DataFrame,
    *,
    value_col: str,
    cluster_col: str = "seed",
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Resample whole clusters (seeds), averaging folds within each draw."""
    if cluster_col not in df.columns or value_col not in df.columns:
        return (float("nan"), float("nan"))

    clusters = [
        group[value_col].dropna().to_numpy(dtype=np.float64)
        for _, group in df.groupby(cluster_col, sort=False)
    ]
    clusters = [values for values in clusters if values.size > 0]
    n_clusters = len(clusters)
    if n_clusters < 2:
        return (float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=np.float64)
    for draw in range(n_resamples):
        pick = rng.integers(0, n_clusters, size=n_clusters)
        draws[draw] = float(np.mean([clusters[index].mean() for index in pick]))
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(draws, [alpha, 1.0 - alpha])
    return (float(lower), float(upper))


def _midrank(values: NDArray[np.float64]) -> NDArray[np.float64]:
    order = np.argsort(values)
    sorted_values = values[order]
    n_values = len(values)
    ranks = np.zeros(n_values, dtype=np.float64)
    index = 0
    while index < n_values:
        end = index
        while end < n_values and sorted_values[end] == sorted_values[index]:
            end += 1
        ranks[index:end] = 0.5 * (index + end - 1) + 1.0
        index = end
    out = np.empty(n_values, dtype=np.float64)
    out[order] = ranks
    return out


def _fast_delong(
    predictions: NDArray[np.float64], labels: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return AUC vector and covariance matrix; ``predictions`` shape ``(k, n)``."""
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    n_models = predictions.shape[0]
    positives = predictions[:, labels == 1]
    negatives = predictions[:, labels == 0]

    tx = np.empty((n_models, n_pos))
    ty = np.empty((n_models, n_neg))
    tz = np.empty((n_models, n_pos + n_neg))
    for row in range(n_models):
        tx[row] = _midrank(positives[row])
        ty[row] = _midrank(negatives[row])
        tz[row] = _midrank(np.concatenate([positives[row], negatives[row]]))

    aucs = tz[:, :n_pos].sum(axis=1) / (n_pos * n_neg) - (n_pos + 1.0) / (2.0 * n_neg)
    v01 = (tz[:, :n_pos] - tx) / n_neg
    v10 = 1.0 - (tz[:, n_pos:] - ty) / n_pos
    sx = np.cov(v01)
    sy = np.cov(v10)
    covariance = sx / n_pos + sy / n_neg
    return aucs, np.atleast_2d(covariance)


def delong_roc_test(
    y_true: ArrayLike,
    prob_a: ArrayLike,
    prob_b: ArrayLike,
) -> dict[str, float]:
    """Two-sided DeLong test for ``AUC(A) - AUC(B)`` on the same rows."""
    labels = ensure_binary_labels(y_true)
    predictions = np.vstack(
        [
            np.clip(to_positive_probs(prob_a), 0.0, 1.0),
            np.clip(to_positive_probs(prob_b), 0.0, 1.0),
        ]
    )
    aucs, covariance = _fast_delong(predictions, labels)
    variance = covariance[0, 0] + covariance[1, 1] - 2.0 * covariance[0, 1]
    delta = float(aucs[0] - aucs[1])
    if variance <= 0.0:
        return {
            "auc_a": float(aucs[0]),
            "auc_b": float(aucs[1]),
            "delta": delta,
            "z": 0.0,
            "p_value": 1.0,
        }
    z_stat = delta / float(np.sqrt(variance))
    p_value = 2.0 * float(stats.norm.sf(abs(z_stat)))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "delta": delta,
        "z": float(z_stat),
        "p_value": p_value,
    }


def mcnemar_test(
    y_true: ArrayLike,
    pred_a: ArrayLike,
    pred_b: ArrayLike,
    *,
    exact: bool = False,
) -> dict[str, float]:
    """McNemar test on discordant pairs at a fixed decision threshold."""
    labels = ensure_binary_labels(y_true)
    preds_a = np.asarray(pred_a, dtype=np.int64)
    preds_b = np.asarray(pred_b, dtype=np.int64)
    if preds_a.shape != labels.shape or preds_b.shape != labels.shape:
        raise ValueError("Prediction arrays must match y_true shape.")

    correct_a = preds_a == labels
    correct_b = preds_b == labels
    n01 = int((~correct_a & correct_b).sum())  # A wrong, B correct
    n10 = int((correct_a & ~correct_b).sum())  # A correct, B wrong
    if n01 + n10 == 0:
        return {"n01": n01, "n10": n10, "statistic": 0.0, "p_value": 1.0}

    if exact:
        p_value = float(stats.binomtest(n01, n01 + n10, 0.5).pvalue)
        return {
            "n01": n01,
            "n10": n10,
            "statistic": float(n01),
            "p_value": p_value,
        }

    statistic = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    p_value = float(stats.chi2.sf(statistic, df=1))
    return {
        "n01": n01,
        "n10": n10,
        "statistic": float(statistic),
        "p_value": p_value,
    }
