"""Split (inductive) conformal prediction: LAC, Romano APS, and MAPIE parity."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from src.core.types import (
    ConformalMethod,
    to_binary_prob_matrix,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray
    from sklearn.base import BaseEstimator


def _validate_class_indices(y_true: ArrayLike) -> NDArray[np.int64]:
    arr = np.asarray(y_true, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D label array, got shape {arr.shape}.")
    if arr.size > 0 and int(arr.min()) < 0:
        raise ValueError("Class indices must be non-negative.")
    return arr


def _normalize_prob_matrix(y_prob: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(y_prob, dtype=np.float64)
    if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 2):
        return to_binary_prob_matrix(arr)
    if arr.ndim == 2 and arr.shape[1] > 2:
        return arr
    raise ValueError(
        f"Expected 1-D (N,) or 2-D (N, K) probabilities, got shape {arr.shape}."
    )


def _aps_sorted_cum_before(
    y_prob: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Sort class probabilities descending and compute cumulative mass before rank."""
    order = np.argsort(-y_prob, axis=1, kind="stable")
    sorted_prob = np.take_along_axis(y_prob, order, axis=1)
    cum_before = np.cumsum(sorted_prob, axis=1) - sorted_prob
    return order, sorted_prob, cum_before


def _aps_scores(
    y_prob: NDArray[np.float64],
    y_true: NDArray[np.int64],
    *,
    randomized: bool = False,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Compute Romano et al. (2020) APS nonconformity scores.

    For sorted class probabilities ``p_(1) >= ... >= p_(K)``, the score of label
    ``y`` at rank ``r`` is ``cum_before(r) + u * p_y`` where ``cum_before(r)`` is
    the sum of probabilities strictly larger than ``p_y`` in rank order. With
    ``randomized=False`` we use ``u = 0`` (``cum_before``), which ensures rank-0
    scores equal ``0.0`` and never yields empty sets for ``q_hat >= 0``.
    """
    n_rows = y_prob.shape[0]
    order, _, cum_before_sorted = _aps_sorted_cum_before(y_prob)
    ranks = np.argmax(order == y_true[:, None], axis=1)
    rows = np.arange(n_rows)
    true_prob = y_prob[rows, y_true]
    cum_before = cum_before_sorted[rows, ranks]

    if randomized:
        rng = np.random.default_rng(seed)
        u = rng.uniform(0.0, 1.0, size=n_rows)
        return np.asarray(cum_before + u * true_prob, dtype=np.float64)
    return np.asarray(cum_before, dtype=np.float64)


def calibration_scores(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    method: ConformalMethod,
    randomized: bool = False,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Compute per-row nonconformity score for the observed class."""
    labels = _validate_class_indices(y_true)
    probs = _normalize_prob_matrix(y_prob)
    if method == "LAC":
        rows = np.arange(labels.size)
        return np.asarray(1.0 - probs[rows, labels], dtype=np.float64)
    if method == "APS":
        return _aps_scores(probs, labels, randomized=randomized, seed=seed)
    raise ValueError(f"Unsupported conformal method: {method!r}")


def calibrate_quantile(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    method: ConformalMethod,
    alpha: float,
    randomized: bool = False,
    seed: int = 42,
) -> float:
    """Compute the finite-sample conformal quantile ``q_hat``."""
    labels = _validate_class_indices(y_true)
    n_cal = labels.size
    if n_cal == 0:
        raise ValueError("Calibration set is empty.")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    scores = calibration_scores(
        labels, y_prob, method=method, randomized=randomized, seed=seed
    )
    q_level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal))
    return float(np.quantile(scores, q_level, method="lower"))


def conformal_predict_sets_per_row(
    y_prob: ArrayLike,
    *,
    q_hat_per_row: ArrayLike,
    method: ConformalMethod,
    randomized: bool = False,
    allow_empty: bool = False,
    seed: int = 42,
) -> list[set[int]]:
    """Construct prediction sets using per-row thresholds ``q_hat_per_row``."""
    probs = _normalize_prob_matrix(y_prob)
    q_arr = np.asarray(q_hat_per_row, dtype=np.float64)
    n_rows, n_classes = probs.shape
    if q_arr.shape != (n_rows,):
        raise ValueError(
            f"Expected q_hat_per_row shape ({n_rows},), got {q_arr.shape}."
        )

    if method == "LAC":
        included_mask = (1.0 - probs) <= q_arr[:, None]
        if not allow_empty:
            empty_rows = ~included_mask.any(axis=1)
            if empty_rows.any():
                top_classes = np.argmax(probs[empty_rows], axis=1)
                included_mask[empty_rows, top_classes] = True
        return [
            {c for c in range(n_classes) if bool(included_mask[i, c])}
            for i in range(n_rows)
        ]

    if method == "APS":
        order, sorted_prob, cum_before = _aps_sorted_cum_before(probs)

        if randomized:
            rng = np.random.default_rng(seed + 1)
            u = rng.uniform(0.0, 1.0, size=(n_rows, 1))
            scores_sorted = cum_before + u * sorted_prob
        else:
            scores_sorted = cum_before

        included_sorted = scores_sorted <= q_arr[:, None]
        if not allow_empty:
            included_sorted[:, 0] = True

        prediction_sets: list[set[int]] = []
        for i in range(n_rows):
            keep = order[i, included_sorted[i]]
            prediction_sets.append({int(c) for c in keep})
        return prediction_sets

    raise ValueError(f"Unsupported conformal method: {method!r}")


def conformal_predict_sets(
    y_prob: ArrayLike,
    *,
    q_hat: float,
    method: ConformalMethod,
    randomized: bool = False,
    allow_empty: bool = False,
    seed: int = 42,
) -> list[set[int]]:
    """Return the prediction set of class indices for each row."""
    probs = _normalize_prob_matrix(y_prob)
    q_arr = np.full(probs.shape[0], float(q_hat), dtype=np.float64)
    return conformal_predict_sets_per_row(
        probs,
        q_hat_per_row=q_arr,
        method=method,
        randomized=randomized,
        allow_empty=allow_empty,
        seed=seed,
    )


def evaluate_prediction_sets(
    y_true: ArrayLike,
    prediction_sets: list[set[int]],
) -> dict[str, float]:
    """Empirical coverage, mean set size, singleton/doubleton/empty rates."""
    labels = _validate_class_indices(y_true)
    n_rows = labels.size
    if n_rows == 0:
        return {
            "coverage": 0.0,
            "mean_set_size": 0.0,
            "singleton_rate": 0.0,
            "doubleton_rate": 0.0,
            "empty_rate": 0.0,
        }
    if len(prediction_sets) != n_rows:
        raise ValueError(
            f"Length mismatch: y_true has {n_rows} rows, "
            f"prediction_sets has {len(prediction_sets)}."
        )

    covered = sum(int(int(labels[i]) in prediction_sets[i]) for i in range(n_rows))
    sizes = np.array([len(s) for s in prediction_sets], dtype=np.float64)
    return {
        "coverage": covered / n_rows,
        "mean_set_size": float(sizes.mean()),
        "singleton_rate": float(np.mean(sizes == 1.0)),
        "doubleton_rate": float(np.mean(sizes == 2.0)),
        "empty_rate": float(np.mean(sizes == 0.0)),
    }


def cross_check_with_mapie(
    estimator: BaseEstimator,
    X_cal: Any,
    y_cal: ArrayLike,
    X_test: Any,
    y_test: ArrayLike,
    *,
    method: ConformalMethod = "LAC",
    alpha: float = 0.1,
    seed: int = 42,
) -> dict[str, float]:
    """Cross-check from-scratch split conformal results against MAPIE."""
    from mapie.classification import SplitConformalClassifier

    y_cal_arr = _validate_class_indices(y_cal)
    y_test_arr = _validate_class_indices(y_test)
    prob_cal = _normalize_prob_matrix(estimator.predict_proba(X_cal))
    prob_test = _normalize_prob_matrix(estimator.predict_proba(X_test))

    randomized = method == "APS"
    q_hat = calibrate_quantile(
        y_cal_arr,
        prob_cal,
        method=method,
        alpha=alpha,
        randomized=randomized,
        seed=seed,
    )
    ours_sets = conformal_predict_sets(
        prob_test,
        q_hat=q_hat,
        method=method,
        randomized=randomized,
        allow_empty=(method == "APS"),
        seed=seed,
    )
    ours_metrics = evaluate_prediction_sets(y_test_arr, ours_sets)

    score_name = "lac" if method == "LAC" else "aps"
    mapie_clf = SplitConformalClassifier(
        estimator=estimator,
        confidence_level=1.0 - alpha,
        conformity_score=score_name,
        prefit=True,
        random_state=seed,
    ).conformalize(X_cal, y_cal_arr)

    predict_params = {"include_last_label": "randomized"} if method == "APS" else None
    _, mapie_ps = mapie_clf.predict_set(X_test, conformity_score_params=predict_params)
    mapie_bool = mapie_ps[:, :, 0]
    mapie_sets = [
        {c for c in range(mapie_bool.shape[1]) if bool(mapie_bool[i, c])}
        for i in range(mapie_bool.shape[0])
    ]
    mapie_metrics = evaluate_prediction_sets(y_test_arr, mapie_sets)

    mapie_q = float(
        mapie_clf._mapie_classifier.conformity_score_function_.quantiles_[0]
    )
    exact_match = float(
        np.mean([ours_sets[i] == mapie_sets[i] for i in range(len(ours_sets))])
    )
    return {
        "ours_q_hat": q_hat,
        "mapie_q_hat": mapie_q,
        "q_hat_abs_diff": abs(q_hat - mapie_q),
        "ours_coverage": ours_metrics["coverage"],
        "mapie_coverage": mapie_metrics["coverage"],
        "coverage_abs_diff": abs(ours_metrics["coverage"] - mapie_metrics["coverage"]),
        "ours_mean_set_size": ours_metrics["mean_set_size"],
        "mapie_mean_set_size": mapie_metrics["mean_set_size"],
        "mean_set_size_abs_diff": abs(
            ours_metrics["mean_set_size"] - mapie_metrics["mean_set_size"]
        ),
        "exact_set_agreement": exact_match,
    }
