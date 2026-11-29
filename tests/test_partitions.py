"""Unit tests for group-hash-safe fit/cal/conf and tuning/eval partitions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.splitter import (
    compute_feature_hashes,
    split_fit_cal_conf_grouped,
    split_tuning_eval_grouped,
)


def _synthetic_frame(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "age": rng.integers(14000, 23500, size=n),
            "gender": rng.integers(1, 3, size=n),
            "height": rng.integers(150, 190, size=n),
            "weight": rng.uniform(50.0, 105.0, size=n),
            "ap_hi": rng.integers(95, 175, size=n),
            "ap_lo": rng.integers(60, 105, size=n),
            "cholesterol": rng.integers(1, 4, size=n),
            "gluc": rng.integers(1, 4, size=n),
            "smoke": rng.integers(0, 2, size=n),
            "alco": rng.integers(0, 2, size=n),
            "active": rng.integers(0, 2, size=n),
            "cardio": rng.integers(0, 2, size=n),
        }
    )
    # Force duplicate feature vectors to exercise hash grouping.
    duplicate_rows = base.iloc[:50].copy()
    duplicate_rows["id"] = np.arange(n + 1, n + 51)
    return pd.concat([base, duplicate_rows], ignore_index=True)


def test_triple_split_is_hash_disjoint_and_complete() -> None:
    """fit/cal/conf must cover all rows without feature-hash overlap."""
    df = _synthetic_frame()
    triple = split_fit_cal_conf_grouped(
        df, cal_fraction=0.2, conf_fraction=0.25, seed=42
    )
    hashes = compute_feature_hashes(df).to_numpy(dtype=np.uint64)

    fit_h = set(hashes[triple.fit_idx])
    cal_h = set(hashes[triple.cal_idx])
    conf_h = set(hashes[triple.conf_idx])
    assert not (fit_h & cal_h)
    assert not (fit_h & conf_h)
    assert not (cal_h & conf_h)
    assert len(triple.fit_idx) + len(triple.cal_idx) + len(triple.conf_idx) == len(df)


def test_tuning_eval_split_is_hash_disjoint_and_complete() -> None:
    """tune/eval must never share a feature hash and must cover all dev rows."""
    df = _synthetic_frame()
    split = split_tuning_eval_grouped(df, tune_fraction=0.2, seed=42)
    hashes = compute_feature_hashes(df).to_numpy(dtype=np.uint64)
    assert not (set(hashes[split.tune_idx]) & set(hashes[split.eval_idx]))
    assert len(split.tune_idx) + len(split.eval_idx) == len(df)
    assert abs(len(split.tune_idx) / len(df) - 0.2) < 0.05


def test_triple_split_rejects_invalid_fractions() -> None:
    """Invalid cal/conf combinations must fail at the boundary."""
    df = _synthetic_frame(200)
    try:
        split_fit_cal_conf_grouped(df, cal_fraction=0.6, conf_fraction=0.5)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for cal + conf >= 1")
