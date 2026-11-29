"""Calibration metrics: ECE, MCE, reliability curves, slope and intercept."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.core.types import ensure_binary_labels, to_positive_probs

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from src.core.types import BinningStrategy

__all__ = [
    "calibration_slope_intercept",
    "expected_calibration_error",
    "maximum_calibration_error",
    "reliability_diagram_data",
]

_CLIP = 1e-6


def _adaptive_bins(probs: NDArray[np.float64], n_bins: int) -> list[NDArray[np.int64]]:
    order = np.argsort(probs, kind="stable")
    splits = np.array_split(order, min(n_bins, probs.size))
    return [idx.astype(np.int64) for idx in splits if idx.size > 0]


def _uniform_bins(probs: NDArray[np.float64], n_bins: int) -> list[NDArray[np.int64]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[NDArray[np.int64]] = []
    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        in_bin = (
            (probs >= low) & (probs <= high)
            if i == n_bins - 1
            else (probs >= low) & (probs < high)
        )
        bins.append(np.flatnonzero(in_bin).astype(np.int64))
    return bins


def _bin_indices(
    probs: NDArray[np.float64],
    n_bins: int,
    strategy: BinningStrategy,
) -> list[NDArray[np.int64]]:
    if strategy == "adaptive":
        return _adaptive_bins(probs, n_bins)
    return _uniform_bins(probs, n_bins)


def expected_calibration_error(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int = 15,
    strategy: BinningStrategy = "adaptive",
) -> float:
    """Compute Expected Calibration Error with uniform or equal-mass binning."""
    labels = ensure_binary_labels(y_true).astype(np.float64)
    probs = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    if labels.size == 0:
        return 0.0

    total = labels.size
    ece = 0.0
    for idx in _bin_indices(probs, n_bins, strategy):
        if idx.size == 0:
            continue
        confidence = float(probs[idx].mean())
        accuracy = float(labels[idx].mean())
        ece += (idx.size / total) * abs(accuracy - confidence)
    return float(ece)


def maximum_calibration_error(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int = 15,
    strategy: BinningStrategy = "adaptive",
    min_bin_size: int = 30,
) -> float:
    """Max absolute calibration gap over bins with at least ``min_bin_size`` rows."""
    labels = ensure_binary_labels(y_true).astype(np.float64)
    probs = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    if labels.size == 0:
        return 0.0

    bins = [
        idx for idx in _bin_indices(probs, n_bins, strategy) if idx.size >= min_bin_size
    ]
    if not bins:
        return float("nan")
    gaps = [abs(float(labels[idx].mean()) - float(probs[idx].mean())) for idx in bins]
    return float(max(gaps))


def calibration_slope_intercept(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    eps: float = _CLIP,
) -> dict[str, float]:
    """Fit ``y ~ a + b * logit(p)`` and return slope ``b`` and intercept ``a``."""
    labels = ensure_binary_labels(y_true)
    probs = np.clip(to_positive_probs(y_prob), eps, 1.0 - eps)
    logits = np.log(probs / (1.0 - probs)).reshape(-1, 1)

    if np.unique(labels).size < 2:
        return {
            "calibration_slope": float("nan"),
            "calibration_intercept": float("nan"),
        }

    model = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000)
    model.fit(logits, labels)
    return {
        "calibration_slope": float(model.coef_[0, 0]),
        "calibration_intercept": float(model.intercept_[0]),
    }


def reliability_diagram_data(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int = 15,
) -> list[tuple[float, float, int]]:
    """Return ``(mean_confidence, empirical_rate, count)`` per equal-mass bin."""
    labels = ensure_binary_labels(y_true).astype(np.float64)
    probs = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    points: list[tuple[float, float, int]] = [
        (
            float(probs[idx].mean()),
            float(labels[idx].mean()),
            int(idx.size),
        )
        for idx in _adaptive_bins(probs, n_bins)
    ]
    return points
