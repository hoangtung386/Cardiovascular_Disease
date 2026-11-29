"""Shared type aliases and probability/label shape normalization helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

FeatureSetType = Literal["raw_only", "engineered", "engineered_extended"]
ModelFamily = Literal["linear", "tree"]
VariantName = Literal[
    "RAW",
    "CLEAN",
    "CLEAN_WIDE",
    "CLEAN_REPAIR",
    "CLEAN_QUANTILE_P4",
    "CLEAN_STRICT_AHA",
]
ConformalMethod = Literal["LAC", "APS"]
NoiseAction = Literal["reweight", "prune"]
BinningStrategy = Literal["uniform", "adaptive"]
CalibrationMethodName = Literal["platt", "isotonic", "temperature", "beta"]
ConfidenceMethod = Literal["max_prob", "margin", "entropy", "neg_set_size", "random"]
ScalerType = Literal["standard", "robust", "none"]
CleanMode = Literal["absolute", "quantile"]

_BINARY_NUM_CLASSES = 2


def to_positive_probs(y_prob: ArrayLike) -> NDArray[np.float64]:
    """Normalize 1-D ``(N,)`` or 2-D ``(N, 2)`` probabilities to 1-D positive scores."""
    arr = np.asarray(y_prob, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.ndim == _BINARY_NUM_CLASSES and arr.shape[1] == _BINARY_NUM_CLASSES:
        return arr[:, 1]
    raise ValueError(
        f"Expected 1-D (N,) or 2-D (N, 2) probabilities, got shape {arr.shape}."
    )


def to_binary_prob_matrix(y_prob: ArrayLike) -> NDArray[np.float64]:
    """Normalize 1-D ``(N,)`` or 2-D ``(N, 2)`` probabilities to 2-D ``[1-p, p]``."""
    arr = np.asarray(y_prob, dtype=np.float64)
    if arr.ndim == 1:
        clipped = np.clip(arr, 0.0, 1.0)
        return np.column_stack([1.0 - clipped, clipped]).astype(np.float64)
    if arr.ndim == _BINARY_NUM_CLASSES and arr.shape[1] == _BINARY_NUM_CLASSES:
        return arr
    raise ValueError(
        f"Expected 1-D (N,) or 2-D (N, 2) probabilities, got shape {arr.shape}."
    )


def ensure_binary_labels(y: ArrayLike) -> NDArray[np.int64]:
    """Validate and cast binary target labels to 1-D ``int64`` in ``{0, 1}``."""
    arr = np.asarray(y, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D label array, got shape {arr.shape}.")
    unique_vals = set(np.unique(arr).tolist())
    if not unique_vals.issubset({0, 1}):
        raise ValueError(
            f"Expected binary labels in {{0, 1}}, got {sorted(unique_vals)}"
        )
    return arr
