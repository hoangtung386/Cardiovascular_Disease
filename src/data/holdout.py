"""Immutable 85/15 holdout manifest and its leakage assertions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from src.core.constants import ID_COL, TARGET_COL
from src.core.io import save_json_with_provenance
from src.data.grouping import build_group_strata, compute_feature_hashes

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class SplitManifest:
    """Immutable 85/15 dev vs. final_test split partition keyed by patient id."""

    seed: int
    test_size: float
    dev_ids: tuple[int, ...]
    test_ids: tuple[int, ...]
    dev_feature_hashes_sha256: str
    test_feature_hashes_sha256: str


def _hash_sha256(values: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, values)).encode("utf-8")).hexdigest()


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
    agg, strata = build_group_strata(df_raw, groups)

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=seed
    )
    _, test_grp_idx = next(splitter.split(agg, strata))

    test_hash_set = set(agg["group_hash"].iloc[test_grp_idx].tolist())
    is_test = groups.isin(test_hash_set).to_numpy()
    test_idx = np.flatnonzero(is_test)
    dev_idx = np.flatnonzero(~is_test)

    dev_ids = tuple(int(v) for v in df_raw.iloc[dev_idx][ID_COL].tolist())
    test_ids = tuple(int(v) for v in df_raw.iloc[test_idx][ID_COL].tolist())

    dev_hashes = sorted(int(v) for v in groups.iloc[dev_idx].unique())
    test_hashes = sorted(int(v) for v in groups.iloc[test_idx].unique())

    if set(dev_hashes) & set(test_hashes):
        raise AssertionError(
            "Leakage detected: feature hash overlap between dev and test!"
        )
    if set(dev_ids) & set(test_ids):
        raise AssertionError(
            "Leakage detected: patient id overlap between dev and test!"
        )

    manifest = SplitManifest(
        seed=seed,
        test_size=round(len(test_ids) / len(df_raw), 6),
        dev_ids=dev_ids,
        test_ids=test_ids,
        dev_feature_hashes_sha256=_hash_sha256(dev_hashes),
        test_feature_hashes_sha256=_hash_sha256(test_hashes),
    )

    if manifest_path is not None:
        save_json_with_provenance(
            {
                "seed": manifest.seed,
                "actual_test_fraction": manifest.test_size,
                "n_dev": len(manifest.dev_ids),
                "n_test": len(manifest.test_ids),
                "dev_target_rate": float(df_raw.iloc[dev_idx][TARGET_COL].mean()),
                "test_target_rate": float(df_raw.iloc[test_idx][TARGET_COL].mean()),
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


def verify_manifest_hashes(
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    manifest: SplitManifest,
) -> None:
    """Fail fast if the dev/test feature-hash fingerprints drifted from the manifest."""
    dev_hashes = sorted(int(v) for v in compute_feature_hashes(dev_df).unique())
    test_hashes = sorted(int(v) for v in compute_feature_hashes(test_df).unique())
    if _hash_sha256(dev_hashes) != manifest.dev_feature_hashes_sha256:
        raise AssertionError("Dev feature-hash fingerprint does not match manifest.")
    if _hash_sha256(test_hashes) != manifest.test_feature_hashes_sha256:
        raise AssertionError("Test feature-hash fingerprint does not match manifest.")
