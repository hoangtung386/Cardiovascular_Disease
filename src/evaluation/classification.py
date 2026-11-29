"""Binary classification metrics for the Phase P1+ evaluation suite."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)

from src.core.types import ensure_binary_labels, to_positive_probs
from src.evaluation.calibration_metrics import (
    calibration_slope_intercept,
    expected_calibration_error,
    maximum_calibration_error,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from src.core.types import BinningStrategy

__all__ = ["compute_classification_metrics"]


def compute_classification_metrics(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    threshold: float = 0.5,
    n_bins: int = 15,
    ece_strategy: BinningStrategy = "adaptive",
) -> dict[str, float]:
    """Compute the full Phase P1 metric suite from labels and probabilities."""
    labels = ensure_binary_labels(y_true)
    probs = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    preds = (probs >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    auc_val = (
        float(roc_auc_score(labels, probs))
        if len(np.unique(labels)) > 1
        else float("nan")
    )

    return {
        "auc": auc_val,
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "brier": float(brier_score_loss(labels, probs)),
        "log_loss": float(log_loss(labels, probs, labels=[0, 1])),
        "ece": expected_calibration_error(
            labels, probs, n_bins=n_bins, strategy=ece_strategy
        ),
        "mce": maximum_calibration_error(
            labels, probs, n_bins=n_bins, strategy=ece_strategy
        ),
        **calibration_slope_intercept(labels, probs),
        "prevalence": float(labels.mean()),
        "n_events": float(labels.sum()),
    }
