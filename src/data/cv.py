"""Grouped cross-validation folds (single seed and repeated)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.data.grouping import build_group_strata, compute_feature_hashes

if TYPE_CHECKING:
    import pandas as pd


def generate_grouped_cv_folds(
    df_train: pd.DataFrame,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return single-seed ``(train_idx, val_idx)`` folds grouped by 11-feature hash."""
    groups = compute_feature_hashes(df_train)
    agg, strata = build_group_strata(df_train, groups)
    group_hashes = agg["group_hash"].to_numpy(dtype=np.uint64)

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for _, val_grp_idx in splitter.split(agg, strata):
        val_hash_set = set(group_hashes[val_grp_idx].tolist())
        is_val = groups.isin(val_hash_set).to_numpy()
        val_idx = np.flatnonzero(is_val)
        train_idx = np.flatnonzero(~is_val)
        folds.append((train_idx, val_idx))
    return folds


def generate_repeated_cv_splits(
    df_dev: pd.DataFrame,
    *,
    n_folds: int = 5,
    seeds: tuple[int, ...] = (42, 101, 202, 303, 404),
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield ``(seed, fold_idx, train_idx, val_idx)`` grouped by 11-feature hash."""
    folds: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for seed in seeds:
        for fold_idx, (train_idx, val_idx) in enumerate(
            generate_grouped_cv_folds(df_dev, n_splits=n_folds, seed=seed)
        ):
            folds.append((seed, fold_idx, train_idx, val_idx))
    return folds
