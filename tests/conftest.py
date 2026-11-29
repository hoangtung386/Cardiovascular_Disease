"""Shared pytest fixtures for dataset loading and variants."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.data.loader import load_raw_dataset
from src.data.variants import CleanThresholds, apply_clean_variant, apply_raw_variant

if TYPE_CHECKING:
    import pandas as pd


@pytest.fixture(scope="session")
def raw_original_df() -> pd.DataFrame:
    """Load the original 70k dataset once per test session.

    Data-dependent tests are skipped on CI or fresh clones where the Kaggle CSV has
    not been downloaded; run ``bash data/download.sh`` to enable them locally.
    """
    try:
        return load_raw_dataset()
    except FileNotFoundError:
        pytest.skip(
            "cardio_train.csv not found; run `bash data/download.sh` to enable "
            "data-dependent tests."
        )


@pytest.fixture(scope="session")
def raw_dedup_df(raw_original_df: pd.DataFrame) -> pd.DataFrame:
    """Return the deduplicated RAW dataset variant."""
    return apply_raw_variant(raw_original_df)


@pytest.fixture(scope="session")
def clean_df(raw_dedup_df: pd.DataFrame) -> pd.DataFrame:
    """Return the primary CLEAN dataset variant."""
    return apply_clean_variant(raw_dedup_df, thresholds=CleanThresholds())
