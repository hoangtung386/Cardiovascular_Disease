"""Leakage-free feature-hash-grouped splitting and immutable holdout manifest."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from src.core.constants import ID_COL, RAW_HASH_COLUMNS, TARGET_COL
from src.core.io import save_json_with_provenance


@dataclass(frozen=True)
class SplitManifest:
    """Immutable 85/15 dev vs. final_test split partition keyed by patient id."""

    seed: int
    test_size: float
    dev_ids: tuple[int, ...]
    test_ids: tuple[int, ...]
    dev_feature_hashes_sha256: str
    test_feature_hashes_sha256: str


def compute_feature_hashes(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...] = RAW_HASH_COLUMNS,
) -> pd.Series:
    """Compute fast deterministic 64-bit hashes over the 11 input feature columns."""
    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns required for feature hashing: {missing}")

    hashed = pd.util.hash_pandas_object(df.loc[:, list(feature_cols)], index=False)
    return pd.Series(hashed.to_numpy(dtype=np.uint64), index=df.index)


def _build_group_strata(
    df: pd.DataFrame,
    groups: pd.Series,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Aggregate rows by feature hash so sklearn splits groups in O(N) time.

    Conflicting-label groups (mean == 0.5) are rounded deterministically via
    banker's rounding (round-to-even -> 0) so stratification stays stable.
    """
    group_frame = pd.DataFrame(
        {
            "group_hash": groups.to_numpy(dtype=np.uint64),
            TARGET_COL: df[TARGET_COL].to_numpy(dtype=np.int64),
        }
    )
    agg = (
        group_frame.groupby("group_hash", sort=False)[TARGET_COL]
        .mean()
        .round()
        .astype(np.int64)
        .reset_index()
    )
    strata = agg[TARGET_COL].to_numpy(dtype=np.int64)
    return agg, strata


def create_locked_holdout_split(
    df_raw: pd.DataFrame,
    *,
    test_size: float = 0.15,
    seed: int = 42,
    manifest_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> SplitManifest:
    """Partition deduplicated RAW data into 85% dev and 15% locked final_test.

    Grouping by exact 11-feature hash guarantees that conflicting-label or duplicate
    feature vectors can never straddle the dev/test boundary.
    """
    if not 0.05 <= test_size <= 0.5:
        raise ValueError(f"test_size must be in [0.05, 0.5], got {test_size}")

    groups = compute_feature_hashes(df_raw)
    agg, strata = _build_group_strata(df_raw, groups)

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=seed
    )
    _, test_grp_idx = next(splitter.split(agg, strata))

    test_hash_set = set(agg["group_hash"].iloc[test_grp_idx].tolist())
    is_test = groups.isin(test_hash_set).to_numpy()
    best_test_idx = np.flatnonzero(is_test)
    best_dev_idx = np.flatnonzero(~is_test)

    dev_ids = tuple(int(v) for v in df_raw.iloc[best_dev_idx][ID_COL].tolist())
    test_ids = tuple(int(v) for v in df_raw.iloc[best_test_idx][ID_COL].tolist())

    dev_hashes = sorted(int(v) for v in groups.iloc[best_dev_idx].unique())
    test_hashes = sorted(int(v) for v in groups.iloc[best_test_idx].unique())

    if set(dev_hashes) & set(test_hashes):
        raise AssertionError(
            "Leakage detected: feature hash overlap between dev and test!"
        )
    if set(dev_ids) & set(test_ids):
        raise AssertionError(
            "Leakage detected: patient id overlap between dev and test!"
        )

    dev_sha = hashlib.sha256(",".join(map(str, dev_hashes)).encode("utf-8")).hexdigest()
    test_sha = hashlib.sha256(
        ",".join(map(str, test_hashes)).encode("utf-8")
    ).hexdigest()

    manifest = SplitManifest(
        seed=seed,
        test_size=round(len(test_ids) / len(df_raw), 6),
        dev_ids=dev_ids,
        test_ids=test_ids,
        dev_feature_hashes_sha256=dev_sha,
        test_feature_hashes_sha256=test_sha,
    )

    if manifest_path is not None:
        save_json_with_provenance(
            {
                "seed": manifest.seed,
                "actual_test_fraction": manifest.test_size,
                "n_dev": len(manifest.dev_ids),
                "n_test": len(manifest.test_ids),
                "dev_target_rate": float(df_raw.iloc[best_dev_idx][TARGET_COL].mean()),
                "test_target_rate": float(
                    df_raw.iloc[best_test_idx][TARGET_COL].mean()
                ),
                "dev_feature_hashes_sha256": manifest.dev_feature_hashes_sha256,
                "test_feature_hashes_sha256": manifest.test_feature_hashes_sha256,
                "dev_ids": list(manifest.dev_ids),
                "test_ids": list(manifest.test_ids),
            },
            manifest_path,
            seed=seed,
            config=config,
        )

    return manifest


def load_split_manifest(manifest_path: str | Path) -> SplitManifest:
    """Load a persisted split manifest from disk."""
    with Path(manifest_path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return SplitManifest(
        seed=int(data["seed"]),
        test_size=float(data["actual_test_fraction"]),
        dev_ids=tuple(int(v) for v in data["dev_ids"]),
        test_ids=tuple(int(v) for v in data["test_ids"]),
        dev_feature_hashes_sha256=str(data["dev_feature_hashes_sha256"]),
        test_feature_hashes_sha256=str(data["test_feature_hashes_sha256"]),
    )


def apply_holdout_split(
    df_variant: pd.DataFrame,
    manifest: SplitManifest,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slice any dataset variant cleanly into ``(dev_df, test_df)`` using locked IDs."""
    dev_id_set = set(manifest.dev_ids)
    test_id_set = set(manifest.test_ids)
    dev_df = df_variant[df_variant[ID_COL].isin(dev_id_set)].reset_index(drop=True)
    test_df = df_variant[df_variant[ID_COL].isin(test_id_set)].reset_index(drop=True)

    if len(dev_df) + len(test_df) != len(df_variant):
        n_missing = len(df_variant) - (len(dev_df) + len(test_df))
        raise ValueError(
            f"Holdout manifest does not cover {n_missing} rows in df_variant."
        )
    return dev_df, test_df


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
    agg, strata = _build_group_strata(df_train, groups)

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=cal_fraction, random_state=seed
    )
    _, cal_grp_idx = next(splitter.split(agg, strata))
    cal_hash_set = set(agg["group_hash"].iloc[cal_grp_idx].tolist())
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


def generate_grouped_cv_folds(
    df_train: pd.DataFrame,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return single-seed ``(train_idx, val_idx)`` folds grouped by 11-feature hash."""
    groups = compute_feature_hashes(df_train)
    agg, strata = _build_group_strata(df_train, groups)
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
