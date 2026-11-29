"""Split (inductive) conformal prediction: LAC scores, Romano APS, and sets."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.core.types import to_binary_prob_matrix

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from src.core.types import ConformalMethod

__all__ = [
    "calibrate_quantile",
    "calibration_scores",
    "conformal_predict_sets",
    "conformal_predict_sets_per_row",
    "evaluate_prediction_sets",
    "normalize_prob_matrix",
    "validate_class_indices",
]


def validate_class_indices(y_true: ArrayLike) -> NDArray[np.int64]:
    """Validate class-index labels and return a 1-D ``int64`` array."""
    arr = np.asarray(y_true, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D label array, got shape {arr.shape}.")
    if arr.size > 0 and int(arr.min()) < 0:
        raise ValueError("Class indices must be non-negative.")
    return arr


def normalize_prob_matrix(y_prob: ArrayLike) -> NDArray[np.float64]:
    """Normalize 1-D binary scores or 2-D probability matrices to ``(N, K)``."""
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
    ``randomized=False`` we use ``u = 0``, which ensures rank-0 scores equal ``0.0``
    and never yields empty sets for ``q_hat >= 0``.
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
    labels = validate_class_indices(y_true)
    probs = normalize_prob_matrix(y_prob)
    if method == "LAC":
        return np.asarray(1.0 - probs[np.arange(labels.size), labels], dtype=np.float64)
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
    labels = validate_class_indices(y_true)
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
    probs = normalize_prob_matrix(y_prob)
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
    probs = normalize_prob_matrix(y_prob)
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
    labels = validate_class_indices(y_true)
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
    sizes = np.array([len(item) for item in prediction_sets], dtype=np.float64)
    return {
        "coverage": covered / n_rows,
        "mean_set_size": float(sizes.mean()),
        "singleton_rate": float(np.mean(sizes == 1.0)),
        "doubleton_rate": float(np.mean(sizes == 2.0)),
        "empty_rate": float(np.mean(sizes == 0.0)),
    }
