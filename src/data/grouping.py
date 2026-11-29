"""Feature-hash grouping primitives shared by every leakage-safe splitter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.constants import RAW_HASH_COLUMNS, TARGET_COL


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


def build_group_strata(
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


def assert_disjoint_partitions(
    partitions: dict[str, np.ndarray],
    hashes: np.ndarray,
) -> None:
    """Assert that row partitions have no row or feature-hash overlap."""
    names = list(partitions)
    covered: list[np.ndarray] = []
    for name in names:
        idx = partitions[name]
        for other in covered:
            if np.intersect1d(idx, other).size:
                raise AssertionError(
                    f"Row overlap detected involving partition {name!r}"
                )
        covered.append(idx)

    for i, left in enumerate(names):
        left_hashes = set(hashes[partitions[left]].tolist())
        for right in names[i + 1 :]:
            right_hashes = set(hashes[partitions[right]].tolist())
            if left_hashes & right_hashes:
                raise AssertionError(
                    f"Feature-hash leakage between {left!r} and {right!r}"
                )
