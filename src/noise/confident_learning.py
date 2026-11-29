"""Label-noise detection via fold-safe confident learning (Northcutt et al., 2021)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.core.constants import TARGET_COL
from src.core.types import (
    NoiseAction,
    ensure_binary_labels,
    to_binary_prob_matrix,
)
from src.data.splitter import generate_grouped_cv_folds

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd
    from numpy.typing import ArrayLike, NDArray
    from sklearn.pipeline import Pipeline


def confident_learning_scores(
    y_true: ArrayLike,
    y_prob: ArrayLike,
) -> NDArray[np.float64]:
    """Return the predicted probability assigned to each row's given label."""
    labels = ensure_binary_labels(y_true)
    probs = to_binary_prob_matrix(y_prob)
    rows = np.arange(labels.size)
    return np.asarray(probs[rows, labels], dtype=np.float64)


def confident_learning_thresholds(
    y_true: ArrayLike,
    y_prob: ArrayLike,
) -> NDArray[np.float64]:
    """Compute per-class self-confidence ``t_c = E[p(y=c) | given_label == c]``."""
    labels = ensure_binary_labels(y_true)
    probs = to_binary_prob_matrix(y_prob)
    thresholds = np.zeros(probs.shape[1], dtype=np.float64)
    for c in range(probs.shape[1]):
        in_given_class = labels == c
        if in_given_class.any():
            thresholds[c] = float(probs[in_given_class, c].mean())
        else:
            thresholds[c] = 0.5
    return thresholds


def confident_learning_mask(
    y_true: ArrayLike,
    y_prob: ArrayLike,
) -> NDArray[np.bool_]:
    """Flag rows whose given-label probability falls below the class self-confidence."""
    labels = ensure_binary_labels(y_true)
    probs = to_binary_prob_matrix(y_prob)
    given_label_prob = confident_learning_scores(labels, probs)
    thresholds = confident_learning_thresholds(labels, probs)
    return given_label_prob < thresholds[labels]


def noise_robust_weights(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    action: NoiseAction = "reweight",
    downweight: float = 0.1,
) -> NDArray[np.float64]:
    """Sample weights that down-weight (``reweight``) or remove (``prune``) noise."""
    if not 0.0 <= downweight <= 1.0:
        raise ValueError(f"downweight must be in [0, 1], got {downweight}")
    labels = ensure_binary_labels(y_true)
    noisy = confident_learning_mask(labels, y_prob)
    if action == "prune":
        return np.where(noisy, 0.0, 1.0).astype(np.float64)
    if action == "reweight":
        return np.where(noisy, float(downweight), 1.0).astype(np.float64)
    raise ValueError(f"Unsupported noise action: {action!r}")


def compute_oof_probabilities_grouped(
    pipeline_factory: Callable[[], Pipeline],
    df_train: pd.DataFrame,
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Generate strictly within-train OOF probabilities grouped by 11-feature hash."""
    folds = generate_grouped_cv_folds(df_train, n_splits=n_folds, seed=seed)
    y_train = df_train[TARGET_COL].to_numpy(dtype=np.int64)
    oof_probs = np.zeros((len(df_train), 2), dtype=np.float64)

    for tr_idx, va_idx in folds:
        pipe = pipeline_factory()
        pipe.fit(df_train.iloc[tr_idx], y_train[tr_idx])
        probs = to_binary_prob_matrix(pipe.predict_proba(df_train.iloc[va_idx]))
        oof_probs[va_idx] = probs
    return oof_probs
