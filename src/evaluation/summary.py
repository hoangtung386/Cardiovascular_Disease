"""Repeated-CV metric aggregation with seed-cluster bootstrap confidence intervals."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.evaluation.significance import (
    bootstrap_confidence_interval,
    cluster_bootstrap_ci,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["summarize_repeated_cv_metrics"]


def summarize_repeated_cv_metrics(
    per_fold_df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Aggregate per-fold metrics into mean, std, and 95% CI.

    When ``per_fold_df`` contains a ``seed`` column, the CI resamples whole seeds
    (clusters) instead of treating correlated folds as independent observations.
    """
    has_seed = "seed" in per_fold_df.columns
    records: list[dict[str, Any]] = []
    for key, group in per_fold_df.groupby(list(group_cols), sort=False):
        key_tuple = key if isinstance(key, tuple) else (key,)
        row: dict[str, Any] = dict(zip(group_cols, key_tuple, strict=True))
        row["n_evals"] = len(group)
        row["n_seeds"] = int(group["seed"].nunique()) if has_seed else 1
        row["n_folds"] = (
            int(group.groupby("seed")["fold"].nunique().max())
            if has_seed and "fold" in group.columns
            else len(group)
        )
        row["ci_method"] = "cluster_bootstrap_by_seed" if has_seed else "fold_bootstrap"

        for col in metric_cols:
            if col not in group.columns:
                continue
            values = group[col].dropna().to_numpy(dtype=np.float64)
            if values.size == 0:
                row[f"{col}_mean"] = float("nan")
                row[f"{col}_std"] = float("nan")
                row[f"{col}_ci_low"] = float("nan")
                row[f"{col}_ci_high"] = float("nan")
                continue

            if has_seed:
                ci_low, ci_high = cluster_bootstrap_ci(
                    group,
                    value_col=col,
                    cluster_col="seed",
                    n_resamples=n_bootstrap,
                    seed=seed,
                )
            else:
                ci_low, ci_high = bootstrap_confidence_interval(
                    values, n_resamples=n_bootstrap, seed=seed
                )
            row[f"{col}_mean"] = float(values.mean())
            row[f"{col}_std"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
            row[f"{col}_ci_low"] = ci_low
            row[f"{col}_ci_high"] = ci_high
        records.append(row)
    return pd.DataFrame(records)
