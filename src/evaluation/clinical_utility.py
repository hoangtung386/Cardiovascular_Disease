"""Decision curve analysis (net benefit) for clinical utility comparisons."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.core.types import ensure_binary_labels, to_positive_probs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

__all__ = ["decision_curve"]


def decision_curve(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Net benefit across threshold probabilities for model, treat-all, treat-none."""
    labels = ensure_binary_labels(y_true)
    probs = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    n_rows = labels.size
    prevalence = float(labels.mean())
    grid = (
        np.arange(0.01, 0.51, 0.01)
        if thresholds is None
        else np.asarray(list(thresholds), dtype=np.float64)
    )

    rows: list[dict[str, float]] = []
    for threshold in grid:
        pred = (probs >= threshold).astype(np.int64)
        tp = int(((pred == 1) & (labels == 1)).sum())
        fp = int(((pred == 1) & (labels == 0)).sum())
        odds = float(threshold) / (1.0 - float(threshold))
        rows.append(
            {
                "threshold": float(threshold),
                "net_benefit_model": tp / n_rows - (fp / n_rows) * odds,
                "net_benefit_all": prevalence - (1.0 - prevalence) * odds,
                "net_benefit_none": 0.0,
            }
        )
    return pd.DataFrame(rows)
