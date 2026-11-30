"""Mondrian (group-conditional) conformal prediction with small-group fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from src.core.types import ensure_binary_labels, to_binary_prob_matrix
from src.uncertainty.conformal import (
    calibrate_quantile,
    class_conditional_lac_prediction_sets,
    conformal_predict_sets_per_row,
    evaluate_prediction_sets,
)

if TYPE_CHECKING:
    from typing import Any

    from numpy.typing import ArrayLike, NDArray

    from src.core.types import ConformalMethod

__all__ = [
    "MondrianQuantiles",
    "class_conditional_lac_conformal",
    "fit_mondrian_quantiles",
    "mondrian_conformal",
    "predict_mondrian_sets",
]


@dataclass(frozen=True)
class MondrianQuantiles:
    """Fitted marginal and per-group conformal quantiles plus audit metadata."""

    marginal_q: float
    per_group_q: dict[int, float]
    status: dict[int, str]
    n_cal_group: dict[int, int]


def fit_mondrian_quantiles(
    *,
    y_cal: ArrayLike,
    y_prob_cal: ArrayLike,
    groups_cal: ArrayLike,
    method: ConformalMethod,
    alpha: float,
    randomized: bool = False,
    seed: int = 42,
    min_group_size: int = 50,
    fallback: Literal["marginal", "error"] = "marginal",
) -> MondrianQuantiles:
    """Fit marginal and per-group conformal quantiles strictly on calibration data.

    Groups smaller than ``min_group_size`` fall back to the marginal quantile and
    are flagged ``"fallback_marginal"``; with ``fallback="error"`` they raise.
    """
    labels = ensure_binary_labels(y_cal)
    probs = to_binary_prob_matrix(y_prob_cal)
    groups = np.asarray(groups_cal, dtype=np.int64)
    if groups.shape != labels.shape:
        raise ValueError("groups_cal and y_cal must have identical 1-D shapes.")
    if min_group_size < 2:
        raise ValueError("min_group_size must be >= 2.")

    marginal_q = calibrate_quantile(
        labels,
        probs,
        method=method,
        alpha=alpha,
        randomized=randomized,
        seed=seed,
    )

    per_group_q: dict[int, float] = {}
    status: dict[int, str] = {}
    n_cal_group: dict[int, int] = {}
    for group in np.unique(groups):
        mask = groups == group
        n_group = int(mask.sum())
        n_cal_group[int(group)] = n_group
        if n_group < min_group_size:
            if fallback == "error":
                raise ValueError(
                    f"Group {int(group)} has only {n_group} calibration rows "
                    f"(< min_group_size={min_group_size})."
                )
            per_group_q[int(group)] = marginal_q
            status[int(group)] = "fallback_marginal"
            continue
        per_group_q[int(group)] = calibrate_quantile(
            labels[mask],
            probs[mask],
            method=method,
            alpha=alpha,
            randomized=randomized,
            seed=seed,
        )
        status[int(group)] = "group"

    return MondrianQuantiles(
        marginal_q=marginal_q,
        per_group_q=per_group_q,
        status=status,
        n_cal_group=n_cal_group,
    )


def predict_mondrian_sets(
    *,
    y_prob_test: ArrayLike,
    groups_test: ArrayLike,
    quantiles: MondrianQuantiles,
    method: ConformalMethod,
    randomized: bool = False,
    allow_empty: bool = False,
    seed: int = 42,
) -> tuple[list[set[int]], NDArray[np.float64]]:
    """Construct Mondrian prediction sets using per-group ``q_hat``."""
    probs = to_binary_prob_matrix(y_prob_test)
    groups = np.asarray(groups_test, dtype=np.int64)
    if groups.shape != (probs.shape[0],):
        raise ValueError("groups_test length must match y_prob_test rows.")

    q_hat_per_row = np.array(
        [quantiles.per_group_q.get(int(g), quantiles.marginal_q) for g in groups],
        dtype=np.float64,
    )
    prediction_sets = conformal_predict_sets_per_row(
        probs,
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
    min_group_size: int = 50,
    fallback: Literal["marginal", "error"] = "marginal",
) -> dict[str, Any]:
    """Fit per-group quantiles on calibration data and evaluate on test data."""
    labels_test = ensure_binary_labels(y_test)
    groups_test_arr = np.asarray(groups_test, dtype=np.int64)

    quantiles = fit_mondrian_quantiles(
        y_cal=y_cal,
        y_prob_cal=y_prob_cal,
        groups_cal=groups_cal,
        method=method,
        alpha=alpha,
        randomized=randomized,
        seed=seed,
        min_group_size=min_group_size,
        fallback=fallback,
    )
    prediction_sets, _ = predict_mondrian_sets(
        y_prob_test=y_prob_test,
        groups_test=groups_test_arr,
        quantiles=quantiles,
        method=method,
        randomized=randomized,
        allow_empty=allow_empty,
        seed=seed,
    )

    metrics = evaluate_prediction_sets(labels_test, prediction_sets)
    target_coverage = 1.0 - alpha
    per_group_metrics: dict[str, dict[str, float]] = {}
    for group in np.unique(groups_test_arr):
        idx = np.flatnonzero(groups_test_arr == group)
        subset = [prediction_sets[i] for i in idx]
        group_metrics = evaluate_prediction_sets(labels_test[idx], subset)
        group_metrics["coverage_gap_vs_target"] = (
            group_metrics["coverage"] - target_coverage
        )
        group_metrics["set_size_delta_vs_marginal"] = (
            group_metrics["mean_set_size"] - metrics["mean_set_size"]
        )
        per_group_metrics[str(int(group))] = group_metrics

    group_covs = [item["coverage"] for item in per_group_metrics.values()]
    coverage_gap = float(max(group_covs) - min(group_covs)) if group_covs else 0.0

    return {
        "marginal_q_hat": quantiles.marginal_q,
        "per_group_q_hat": quantiles.per_group_q,
        "per_group_status": quantiles.status,
        "per_group_n_cal": quantiles.n_cal_group,
        "metrics": metrics,
        "per_group_metrics": per_group_metrics,
        "coverage_gap": coverage_gap,
        "prediction_sets": prediction_sets,
    }


def class_conditional_lac_conformal(
    *,
    y_cal: ArrayLike,
    y_prob_cal: ArrayLike,
    y_test: ArrayLike,
    y_prob_test: ArrayLike,
    alpha: float,
    min_group_size: int = 2,
) -> dict[str, Any]:
    """Evaluate label-conditional LAC using candidate-class-specific quantiles."""
    labels_test = ensure_binary_labels(y_test)
    prediction_sets, q_by_class, n_by_class, status_by_class = (
        class_conditional_lac_prediction_sets(
            y_cal,
            y_prob_cal,
            y_prob_test,
            alpha=alpha,
            min_group_size=min_group_size,
        )
    )
    metrics = evaluate_prediction_sets(labels_test, prediction_sets)
    per_class_metrics: dict[str, dict[str, float]] = {}
    target_coverage = 1.0 - alpha
    for class_index in (0, 1):
        mask = labels_test == class_index
        class_metrics = evaluate_prediction_sets(
            labels_test[mask],
            [prediction_sets[i] for i in np.flatnonzero(mask)],
        )
        class_metrics["coverage_gap_vs_target"] = (
            class_metrics["coverage"] - target_coverage
        )
        class_metrics["set_size_delta_vs_marginal"] = (
            class_metrics["mean_set_size"] - metrics["mean_set_size"]
        )
        per_class_metrics[str(class_index)] = class_metrics

    class_coverages = [item["coverage"] for item in per_class_metrics.values()]
    return {
        "marginal_q_hat": None,
        "per_group_q_hat": q_by_class,
        "per_group_status": status_by_class,
        "per_group_n_cal": n_by_class,
        "metrics": metrics,
        "per_group_metrics": per_class_metrics,
        "coverage_gap": (
            float(max(class_coverages) - min(class_coverages))
            if class_coverages
            else 0.0
        ),
        "prediction_sets": prediction_sets,
    }
