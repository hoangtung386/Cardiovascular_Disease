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

from src.utils.io import save_json_with_provenance

RAW_HASH_COLUMNS: tuple[str, ...] = (
    "age",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
)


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
    """Aggregate rows by feature hash so sklearn splits groups in O(N) time."""
    group_frame = pd.DataFrame(
        {
            "group_hash": groups.to_numpy(dtype=np.uint64),
            "cardio": df["cardio"].to_numpy(dtype=np.int64),
        }
    )
    agg = (
        group_frame.groupby("group_hash", sort=False)["cardio"]
        .mean()
        .round()
        .astype(np.int64)
        .reset_index()
    )
    strata = agg["cardio"].to_numpy(dtype=np.int64)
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

    dev_ids = tuple(int(v) for v in df_raw.iloc[best_dev_idx]["id"].tolist())
    test_ids = tuple(int(v) for v in df_raw.iloc[best_test_idx]["id"].tolist())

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
                "dev_target_rate": float(df_raw.iloc[best_dev_idx]["cardio"].mean()),
                "test_target_rate": float(df_raw.iloc[best_test_idx]["cardio"].mean()),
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
    """Slice any dataset variant cleanly into (dev_df, test_df) using locked IDs."""
    dev_id_set = set(manifest.dev_ids)
    test_id_set = set(manifest.test_ids)
    dev_df = df_variant[df_variant["id"].isin(dev_id_set)].reset_index(drop=True)
    test_df = df_variant[df_variant["id"].isin(test_id_set)].reset_index(drop=True)
    return dev_df, test_df


def generate_repeated_cv_splits(
    df_dev: pd.DataFrame,
    *,
    n_folds: int = 5,
    seeds: tuple[int, ...] = (42, 101, 202, 303, 404),
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield (seed, fold_idx, train_idx, val_idx) grouped by 11-feature hash."""
    groups = compute_feature_hashes(df_dev)
    agg, strata = _build_group_strata(df_dev, groups)
    group_hashes = agg["group_hash"].to_numpy(dtype=np.uint64)

    folds: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for seed in seeds:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold_idx, (_, val_grp_idx) in enumerate(splitter.split(agg, strata)):
            val_hash_set = set(group_hashes[val_grp_idx].tolist())
            is_val = groups.isin(val_hash_set).to_numpy()
            val_idx = np.flatnonzero(is_val)
            train_idx = np.flatnonzero(~is_val)
            folds.append((seed, fold_idx, train_idx, val_idx))
    return folds
