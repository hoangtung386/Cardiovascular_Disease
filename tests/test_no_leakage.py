"""Unit tests enforcing zero leakage across dev/test, CV, calibration & inner CV."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.data.splitter import (
    apply_holdout_split,
    compute_feature_hashes,
    create_locked_holdout_split,
    generate_grouped_cv_folds,
    generate_repeated_cv_splits,
    load_split_manifest,
    split_train_calibration_grouped,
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


def test_apply_holdout_split_rejects_unmapped_ids(raw_dedup_df: pd.DataFrame) -> None:
    """Verify apply_holdout_split raises when rows are missing from the manifest."""
    manifest = create_locked_holdout_split(
        raw_dedup_df.iloc[:1000], test_size=0.15, seed=42
    )
    with pytest.raises(ValueError, match="does not cover"):
        apply_holdout_split(raw_dedup_df.iloc[:1200], manifest)


def test_zero_overlap_inside_repeated_cv(raw_dedup_df: pd.DataFrame) -> None:
    """Verify repeated grouped CV splits keep identical feature vectors together."""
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


def test_train_calibration_grouped_split_zero_leakage(
    raw_dedup_df: pd.DataFrame,
) -> None:
    """Verify train_fit vs. calibration split keeps duplicate features together."""
    fit_df, cal_df = split_train_calibration_grouped(
        raw_dedup_df, cal_fraction=0.25, seed=42
    )
    assert len(fit_df) + len(cal_df) == len(raw_dedup_df)
    assert set(fit_df["id"]).isdisjoint(set(cal_df["id"]))
    assert set(compute_feature_hashes(fit_df)).isdisjoint(
        set(compute_feature_hashes(cal_df))
    )


def test_inner_grouped_cv_zero_leakage(raw_dedup_df: pd.DataFrame) -> None:
    """Verify inner CV folds used by tuning/OOF maintain zero feature-hash overlap."""
    sub = raw_dedup_df.iloc[:5000].reset_index(drop=True)
    folds = generate_grouped_cv_folds(sub, n_splits=5, seed=42)
    hashes = compute_feature_hashes(sub)
    for tr_idx, va_idx in folds:
        assert set(hashes.iloc[tr_idx]).isdisjoint(set(hashes.iloc[va_idx]))
