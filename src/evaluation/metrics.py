"""Classification and calibration metrics for Phase P1+ evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)

from src.core.types import (
    BinningStrategy,
    ensure_binary_labels,
    to_positive_probs,
)
from src.evaluation.significance import bootstrap_confidence_interval

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike


def expected_calibration_error(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int = 15,
    strategy: BinningStrategy = "adaptive",
) -> float:
    """Compute Expected Calibration Error with uniform or equal-mass binning."""
    y_true_arr = ensure_binary_labels(y_true).astype(np.float64)
    y_prob_arr = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    if y_true_arr.size == 0:
        return 0.0

    if strategy == "adaptive":
        order = np.argsort(y_prob_arr, kind="stable")
        splits = np.array_split(order, min(n_bins, y_true_arr.size))
        bin_indices = [idx for idx in splits if idx.size > 0]
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        bin_indices = []
        for i in range(n_bins):
            low, high = edges[i], edges[i + 1]
            in_bin = (
                (y_prob_arr >= low) & (y_prob_arr <= high)
                if i == n_bins - 1
                else (y_prob_arr >= low) & (y_prob_arr < high)
            )
            bin_indices.append(np.flatnonzero(in_bin))

    total = y_true_arr.size
    ece = 0.0
    for idx in bin_indices:
        if idx.size == 0:
            continue
        confidence = float(y_prob_arr[idx].mean())
        accuracy = float(y_true_arr[idx].mean())
        ece += (idx.size / total) * abs(accuracy - confidence)
    return float(ece)


def reliability_diagram_data(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int = 15,
) -> list[tuple[float, float, int]]:
    """Return ``(mean_confidence, empirical_rate, count)`` per equal-mass bin."""
    y_true_arr = ensure_binary_labels(y_true).astype(np.float64)
    y_prob_arr = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    order = np.argsort(y_prob_arr, kind="stable")
    splits = np.array_split(order, min(n_bins, y_true_arr.size))
    points: list[tuple[float, float, int]] = []
    for idx in splits:
        if idx.size == 0:
            continue
        points.append(
            (
                float(y_prob_arr[idx].mean()),
                float(y_true_arr[idx].mean()),
                int(idx.size),
            )
        )
    return points


def compute_classification_metrics(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    threshold: float = 0.5,
    n_bins: int = 15,
    ece_strategy: BinningStrategy = "adaptive",
) -> dict[str, float]:
    """Compute the full Phase P1 metric suite from labels and probabilities."""
    y_true_arr = ensure_binary_labels(y_true)
    y_prob_arr = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    y_pred = (y_prob_arr >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    auc_val = (
        float(roc_auc_score(y_true_arr, y_prob_arr))
        if len(np.unique(y_true_arr)) > 1
        else float("nan")
    )

    return {
        "auc": auc_val,
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "brier": float(brier_score_loss(y_true_arr, y_prob_arr)),
        "log_loss": float(log_loss(y_true_arr, y_prob_arr, labels=[0, 1])),
        "ece": expected_calibration_error(
            y_true_arr, y_prob_arr, n_bins=n_bins, strategy=ece_strategy
        ),
    }


def summarize_repeated_cv_metrics(
    per_fold_df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Aggregate per-fold metrics into mean, std, and 95% bootstrap CI."""
    records: list[dict[str, Any]] = []
    for key, group in per_fold_df.groupby(list(group_cols), sort=False):
        key_tuple = key if isinstance(key, tuple) else (key,)
        row: dict[str, Any] = dict(zip(group_cols, key_tuple, strict=True))
        row["n_evals"] = len(group)
        for col in metric_cols:
            vals = group[col].dropna().to_numpy(dtype=np.float64)
            if vals.size == 0:
                row[f"{col}_mean"] = float("nan")
                row[f"{col}_std"] = float("nan")
                row[f"{col}_ci_low"] = float("nan")
                row[f"{col}_ci_high"] = float("nan")
            else:
                ci_low, ci_high = bootstrap_confidence_interval(
                    vals, n_resamples=n_bootstrap, seed=seed
                )
                row[f"{col}_mean"] = float(vals.mean())
                row[f"{col}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
                row[f"{col}_ci_low"] = ci_low
                row[f"{col}_ci_high"] = ci_high
        records.append(row)
    return pd.DataFrame(records)
