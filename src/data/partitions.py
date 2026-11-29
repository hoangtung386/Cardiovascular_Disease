"""Group-hash-safe fit/calibration/conformal and tuning/evaluation partitions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.data.grouping import (
    assert_disjoint_partitions,
    build_group_strata,
    compute_feature_hashes,
)


@dataclass(frozen=True)
class TripleSplit:
    """Group-hash-safe fit / calibration / conformal partition."""

    fit_idx: np.ndarray
    cal_idx: np.ndarray
    conf_idx: np.ndarray


@dataclass(frozen=True)
class TuningSplit:
    """Group-hash-disjoint tuning set that never enters outer CV."""

    tune_idx: np.ndarray
    eval_idx: np.ndarray


def _stratified_group_cut(
    agg: pd.DataFrame,
    strata: np.ndarray,
    *,
    test_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split aggregated groups into ``(train_pos, test_pos)`` with a safe fallback."""
    counts = np.bincount(strata)
    can_stratify = counts.size >= 2 and counts.min() >= 2
    if can_stratify:
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=test_fraction, random_state=seed
        )
        train_pos, test_pos = next(splitter.split(agg, strata))
        return (
            np.asarray(train_pos, dtype=np.int64),
            np.asarray(test_pos, dtype=np.int64),
        )

    rng = np.random.default_rng(seed)
    n_test = max(1, round(test_fraction * len(agg)))
    perm = rng.permutation(len(agg))
    return (
        np.asarray(perm[n_test:], dtype=np.int64),
        np.asarray(perm[:n_test], dtype=np.int64),
    )


def split_train_calibration_grouped(
    df_train: pd.DataFrame,
    *,
    cal_fraction: float = 0.25,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a training fold into ``(fit_df, cal_df)`` grouped by 11-feature hash."""
    if not 0.05 <= cal_fraction <= 0.5:
        raise ValueError(f"cal_fraction must be in [0.05, 0.5], got {cal_fraction}")

    groups = compute_feature_hashes(df_train)
    agg, strata = build_group_strata(df_train, groups)
    _, cal_pos = _stratified_group_cut(
        agg, strata, test_fraction=cal_fraction, seed=seed
    )
    cal_hash_set = set(agg["group_hash"].iloc[cal_pos].tolist())
    is_cal = groups.isin(cal_hash_set).to_numpy()

    fit_df = df_train.loc[~is_cal].reset_index(drop=True)
    cal_df = df_train.loc[is_cal].reset_index(drop=True)

    fit_hashes = set(compute_feature_hashes(fit_df))
    cal_hashes = set(compute_feature_hashes(cal_df))
    if fit_hashes & cal_hashes:
        raise AssertionError("Leakage detected between train_fit and calibration!")
    if len(fit_df) + len(cal_df) != len(df_train):
        raise AssertionError("Row count mismatch in split_train_calibration_grouped!")
    return fit_df, cal_df


def split_fit_cal_conf_grouped(
    df: pd.DataFrame,
    *,
    cal_fraction: float = 0.20,
    conf_fraction: float = 0.25,
    seed: int = 42,
) -> TripleSplit:
    """Split rows into fit/cal/conf by exact feature hash, stratifying on target.

    All rows sharing a feature hash land in the same partition, so conflicting-label
    duplicates can never leak across fit/cal/conf.
    """
    if not 0.0 < cal_fraction < 1.0:
        raise ValueError(f"cal_fraction must be in (0, 1), got {cal_fraction}")
    if not 0.0 < conf_fraction < 1.0:
        raise ValueError(f"conf_fraction must be in (0, 1), got {conf_fraction}")
    if cal_fraction + conf_fraction >= 1.0:
        raise ValueError("cal_fraction + conf_fraction must be < 1")

    groups = compute_feature_hashes(df)
    agg, strata = build_group_strata(df, groups)

    holdout_fraction = cal_fraction + conf_fraction
    fit_pos, hold_pos = _stratified_group_cut(
        agg, strata, test_fraction=holdout_fraction, seed=seed
    )

    hold_agg = agg.iloc[hold_pos].reset_index(drop=True)
    hold_strata = strata[hold_pos]
    relative_conf = conf_fraction / holdout_fraction
    cal_pos, conf_pos = _stratified_group_cut(
        hold_agg, hold_strata, test_fraction=relative_conf, seed=seed + 1
    )

    fit_hashes = set(agg["group_hash"].iloc[fit_pos].tolist())
    cal_hashes = set(hold_agg["group_hash"].iloc[cal_pos].tolist())
    conf_hashes = set(hold_agg["group_hash"].iloc[conf_pos].tolist())

    hash_series = pd.Series(groups.to_numpy(), index=df.index)
    triple = TripleSplit(
        fit_idx=np.flatnonzero(hash_series.isin(fit_hashes).to_numpy()),
        cal_idx=np.flatnonzero(hash_series.isin(cal_hashes).to_numpy()),
        conf_idx=np.flatnonzero(hash_series.isin(conf_hashes).to_numpy()),
    )
    assert_disjoint_partitions(
        {
            "fit": triple.fit_idx,
            "cal": triple.cal_idx,
            "conf": triple.conf_idx,
        },
        groups.to_numpy(dtype=np.uint64),
    )
    if triple.fit_idx.size + triple.cal_idx.size + triple.conf_idx.size != len(df):
        raise AssertionError("Row count mismatch in split_fit_cal_conf_grouped!")
    return triple


def split_tuning_eval_grouped(
    df: pd.DataFrame,
    *,
    tune_fraction: float = 0.20,
    seed: int = 42,
) -> TuningSplit:
    """Carve a group-hash-disjoint tuning set that never enters outer CV."""
    if not 0.05 <= tune_fraction <= 0.40:
        raise ValueError(f"tune_fraction must be in [0.05, 0.40], got {tune_fraction}")

    groups = compute_feature_hashes(df)
    agg, strata = build_group_strata(df, groups)
    _, tune_pos = _stratified_group_cut(
        agg, strata, test_fraction=tune_fraction, seed=seed
    )

    tune_hashes = set(agg["group_hash"].iloc[tune_pos].tolist())
    is_tune = groups.isin(tune_hashes).to_numpy()
    tuning = TuningSplit(
        tune_idx=np.flatnonzero(is_tune),
        eval_idx=np.flatnonzero(~is_tune),
    )
    assert_disjoint_partitions(
        {"tune": tuning.tune_idx, "eval": tuning.eval_idx},
        groups.to_numpy(dtype=np.uint64),
    )
    if tuning.tune_idx.size + tuning.eval_idx.size != len(df):
        raise AssertionError("Row count mismatch in split_tuning_eval_grouped!")
    return tuning


__all__ = [
    "TripleSplit",
    "TuningSplit",
    "split_fit_cal_conf_grouped",
    "split_train_calibration_grouped",
    "split_tuning_eval_grouped",
]
