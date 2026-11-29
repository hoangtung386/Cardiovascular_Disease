"""Bootstrap confidence intervals for holdout metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.core.types import ensure_binary_labels, to_positive_probs

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike, NDArray

__all__ = ["stratified_bootstrap_ci"]


def stratified_bootstrap_ci(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    metric_fn: Callable[[NDArray[np.int64], NDArray[np.float64]], float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile CI resampling within each target class to preserve prevalence."""
    labels = ensure_binary_labels(y_true)
    probs = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if positive.size == 0 or negative.size == 0:
        return (float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=np.float64)
    for draw in range(n_resamples):
        idx = np.concatenate(
            [
                rng.choice(positive, size=positive.size, replace=True),
                rng.choice(negative, size=negative.size, replace=True),
            ]
        )
        draws[draw] = metric_fn(labels[idx], probs[idx])
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(draws, [alpha, 1.0 - alpha])
    return (float(low), float(high))
