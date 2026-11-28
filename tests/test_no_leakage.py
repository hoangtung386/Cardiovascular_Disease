"""Unit tests enforcing zero leakage between dev, test, and CV folds."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.data.splitter import (
    apply_holdout_split,
    compute_feature_hashes,
    create_locked_holdout_split,
    generate_repeated_cv_splits,
    load_split_manifest,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd


def test_zero_overlap_dev_and_locked_test(
    raw_dedup_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Verify zero patient-ID and feature-hash overlap plus manifest round-trip."""
    manifest_file = tmp_path / "split_manifest.json"
    manifest = create_locked_holdout_split(
        raw_dedup_df,
        test_size=0.15,
        seed=42,
        manifest_path=manifest_file,
    )
    reloaded = load_split_manifest(manifest_file)
    assert reloaded == manifest

    raw_dev, raw_test = apply_holdout_split(raw_dedup_df, reloaded)
    assert set(raw_dev["id"]).isdisjoint(set(raw_test["id"]))

    dev_hashes = set(compute_feature_hashes(raw_dev))
    test_hashes = set(compute_feature_hashes(raw_test))
    assert dev_hashes.isdisjoint(test_hashes), "Feature leakage in RAW dev/test!"

    clean_dev, clean_test = apply_holdout_split(clean_df, reloaded)
    assert set(clean_dev["id"]).isdisjoint(set(clean_test["id"]))
    assert set(compute_feature_hashes(clean_dev)).isdisjoint(
        set(compute_feature_hashes(clean_test))
    )


def test_zero_overlap_inside_repeated_cv(raw_dedup_df: pd.DataFrame) -> None:
    """Verify repeated StratifiedGroupKFold splits keep identical features together."""
    manifest = create_locked_holdout_split(raw_dedup_df, test_size=0.15, seed=42)
    raw_dev, _ = apply_holdout_split(raw_dedup_df, manifest)

    expected_splits = 10
    folds = generate_repeated_cv_splits(raw_dev, n_folds=5, seeds=(42, 101))
    assert len(folds) == expected_splits

    all_hashes = compute_feature_hashes(raw_dev)
    for seed, fold_idx, train_idx, val_idx in folds:
        assert set(train_idx).isdisjoint(set(val_idx)), (
            f"Row overlap in seed={seed}, fold={fold_idx}"
        )
        train_hashes = set(all_hashes.iloc[train_idx])
        val_hashes = set(all_hashes.iloc[val_idx])
        assert train_hashes.isdisjoint(val_hashes), (
            f"Feature-hash leakage in seed={seed}, fold={fold_idx}"
        )
