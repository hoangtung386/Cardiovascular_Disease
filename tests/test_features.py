"""Unit tests for row-wise feature engineering and linear vs. tree preprocessing."""

from __future__ import annotations

import warnings

import pandas as pd

from src.core.constants import ENGINEERED_FEATURE_COLUMNS, RAW_FEATURE_COLUMNS
from src.evaluation.subgroups import assign_subgroup_labels
from src.features.engineering import (
    ClinicalFeatureEngineer,
    build_preprocessing_pipeline,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "age": [15000, 18500, 22000],
            "gender": [1, 2, 1],
            "height": [160, 175, 165],
            "weight": [60.0, 85.0, 72.0],
            "ap_hi": [115, 135, 160],
            "ap_lo": [75, 85, 100],
            "cholesterol": [1, 2, 3],
            "gluc": [1, 1, 2],
            "smoke": [0, 1, 0],
            "alco": [0, 0, 1],
            "active": [1, 1, 0],
            "cardio": [0, 1, 1],
        }
    )


def test_clinical_feature_engineer_row_independence() -> None:
    """Ensure engineered features are invariant to batch size (zero leakage)."""
    df = _sample_df()
    eng = ClinicalFeatureEngineer(feature_set="engineered")

    batch_out = eng.fit_transform(df)
    single_out = eng.transform(df.iloc[[1]])

    assert list(batch_out.columns) == list(ENGINEERED_FEATURE_COLUMNS)
    pd.testing.assert_series_equal(batch_out.iloc[1], single_out.iloc[0])


def test_raw_only_feature_set_columns() -> None:
    """Ensure raw_only outputs strictly the 11 raw clinical columns."""
    df = _sample_df()
    eng = ClinicalFeatureEngineer(feature_set="raw_only")
    out = eng.fit_transform(df)
    assert list(out.columns) == list(RAW_FEATURE_COLUMNS)


def test_linear_preprocessing_pipeline_has_no_warnings() -> None:
    """Verify linear preprocessing transforms cleanly without UserWarnings."""
    df = _sample_df()
    n_train = 2
    pipe = build_preprocessing_pipeline(feature_set="engineered", model_family="linear")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        transformed = pipe.fit_transform(df.iloc[:n_train], df["cardio"].iloc[:n_train])
        val_transformed = pipe.transform(df.iloc[[n_train]])

    assert len(caught) == 0, f"Unexpected warnings: {[w.message for w in caught]}"
    assert transformed.shape[0] == n_train
    assert val_transformed.shape[0] == 1
    assert transformed.shape[1] == val_transformed.shape[1]


def test_tree_preprocessing_preserves_ordinal_column_names() -> None:
    """Verify tree family preserves ordinal columns for monotonic constraints."""
    df = _sample_df()
    pipe = build_preprocessing_pipeline(feature_set="engineered", model_family="tree")
    pipe.fit(df)
    out_names = list(pipe.get_feature_names_out())
    assert set(out_names) == set(ENGINEERED_FEATURE_COLUMNS)
    assert "cholesterol" in out_names
    assert "gluc" in out_names
    assert "bp_stage" in out_names


def test_subgroup_labels() -> None:
    """Verify subgroup label assignment returns expected columns and categories."""
    df = _sample_df()
    subgroups = assign_subgroup_labels(df)
    assert list(subgroups.columns) == ["sex", "age_band", "bp_group"]
    assert set(subgroups["bp_group"]) == {"Normotensive/Elevated", "Stage1", "Stage2+"}
