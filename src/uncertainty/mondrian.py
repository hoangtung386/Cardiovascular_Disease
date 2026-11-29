"""Mondrian (group-conditional) conformal prediction (Phase P4).

Fits a separate conformal quantile per group on calibration data so finite-sample
coverage holds conditionally within each subgroup (sex / age band / BP group).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from src.core.types import ensure_binary_labels, to_binary_prob_matrix
from src.uncertainty.split_conformal import (
    ConformalMethod,
    calibrate_quantile,
    conformal_predict_sets_per_row,
    evaluate_prediction_sets,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray


def fit_mondrian_quantiles(
    *,
    y_cal: ArrayLike,
    y_prob_cal: ArrayLike,
    groups_cal: ArrayLike,
    method: ConformalMethod,
    alpha: float,
    randomized: bool = False,
    seed: int = 42,
) -> tuple[float, dict[int, float]]:
    """Fit marginal and per-group conformal quantiles strictly on calibration data."""
    y_cal_arr = ensure_binary_labels(y_cal)
    prob_cal = to_binary_prob_matrix(y_prob_cal)
    grp_cal = np.asarray(groups_cal, dtype=np.int64)
    if grp_cal.shape != y_cal_arr.shape:
        raise ValueError("groups_cal and y_cal must have identical 1-D shapes.")

    marginal_q = calibrate_quantile(
        y_cal_arr,
        prob_cal,
        method=method,
        alpha=alpha,
        randomized=randomized,
        seed=seed,
    )

    per_group_q: dict[int, float] = {}
    for group in np.unique(grp_cal):
        mask = grp_cal == group
        if int(mask.sum()) == 0:
            continue
        per_group_q[int(group)] = calibrate_quantile(
            y_cal_arr[mask],
            prob_cal[mask],
            method=method,
            alpha=alpha,
            randomized=randomized,
            seed=seed,
        )
    return marginal_q, per_group_q


def predict_mondrian_sets(
    *,
    y_prob_test: ArrayLike,
    groups_test: ArrayLike,
    marginal_q: float,
    per_group_q: dict[int, float],
    method: ConformalMethod,
    randomized: bool = False,
    allow_empty: bool = False,
    seed: int = 42,
) -> tuple[list[set[int]], NDArray[np.float64]]:
    """Construct Mondrian prediction sets using per-group ``q_hat``."""
    prob_test = to_binary_prob_matrix(y_prob_test)
    grp_test = np.asarray(groups_test, dtype=np.int64)
    if grp_test.shape != (prob_test.shape[0],):
        raise ValueError("groups_test length must match y_prob_test rows.")

    q_hat_per_row = np.array(
        [per_group_q.get(int(g), marginal_q) for g in grp_test],
        dtype=np.float64,
    )
    prediction_sets = conformal_predict_sets_per_row(
        prob_test,
        q_hat_per_row=q_hat_per_row,
        method=method,
        randomized=randomized,
        allow_empty=allow_empty,
        seed=seed,
    )
    return prediction_sets, q_hat_per_row


def mondrian_conformal(
    *,
    y_cal: ArrayLike,
    y_prob_cal: ArrayLike,
    groups_cal: ArrayLike,
    y_test: ArrayLike,
    y_prob_test: ArrayLike,
    groups_test: ArrayLike,
    method: ConformalMethod,
    alpha: float,
    randomized: bool = False,
    allow_empty: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit per-group quantiles on calibration data and evaluate on test data."""
    y_test_arr = ensure_binary_labels(y_test)
    grp_test = np.asarray(groups_test, dtype=np.int64)

    marginal_q, per_group_q = fit_mondrian_quantiles(
        y_cal=y_cal,
        y_prob_cal=y_prob_cal,
        groups_cal=groups_cal,
        method=method,
        alpha=alpha,
        randomized=randomized,
        seed=seed,
    )
    prediction_sets, _ = predict_mondrian_sets(
        y_prob_test=y_prob_test,
        groups_test=grp_test,
        marginal_q=marginal_q,
        per_group_q=per_group_q,
        method=method,
        randomized=randomized,
        allow_empty=allow_empty,
        seed=seed,
    )

    metrics = evaluate_prediction_sets(y_test_arr, prediction_sets)
    per_group_metrics: dict[str, dict[str, float]] = {}
    for group in np.unique(grp_test):
        idx = np.flatnonzero(grp_test == group)
        subset = [prediction_sets[i] for i in idx]
        per_group_metrics[str(int(group))] = evaluate_prediction_sets(
            y_test_arr[idx], subset
        )

    group_covs = [m["coverage"] for m in per_group_metrics.values()]
    coverage_gap = float(max(group_covs) - min(group_covs)) if group_covs else 0.0

    return {
        "marginal_q_hat": marginal_q,
        "per_group_q_hat": per_group_q,
        "metrics": metrics,
        "per_group_metrics": per_group_metrics,
        "coverage_gap": coverage_gap,
        "prediction_sets": prediction_sets,
    }
