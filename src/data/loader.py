"""Dataset path resolution and schema-validated loading."""

from __future__ import annotations

import glob
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from src.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = get_logger(__name__)

DEFAULT_EXPECTED_COLUMNS: tuple[str, ...] = (
    "id",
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
    "cardio",
)


def resolve_data_path(
    explicit_path: str | Path | None = None,
    candidate_paths: Sequence[str] = (
        "dataset/cardio_train.csv",
        "data/cardio_train.csv",
    ),
    kaggle_glob: str = "/kaggle/input/*/cardio_train.csv",
) -> Path:
    """Locate cardio_train.csv across explicit, local, or Kaggle input paths."""
    if explicit_path is not None:
        path = Path(explicit_path)
        if path.is_file():
            return path
        raise FileNotFoundError(f"Explicit data path does not exist: {path}")

    for candidate in candidate_paths:
        path = Path(candidate)
        if path.is_file():
            return path

    kaggle_matches = sorted(glob.glob(kaggle_glob))
    if kaggle_matches:
        return Path(kaggle_matches[0])

    raise FileNotFoundError(
        "Could not locate cardio_train.csv in local paths or /kaggle/input. "
        "Run `bash data/download.sh` or supply --data-path."
    )


def load_raw_dataset(
    data_path: str | Path | None = None,
    delimiter: str = ";",
    expected_columns: Sequence[str] = DEFAULT_EXPECTED_COLUMNS,
) -> pd.DataFrame:
    """Load the raw Kaggle CVD CSV and enforce delimiter and column schema."""
    resolved = resolve_data_path(explicit_path=data_path)
    df = pd.read_csv(resolved, sep=delimiter)

    expected = list(expected_columns)
    actual = list(df.columns)
    if actual != expected:
        raise ValueError(
            f"Unexpected schema in {resolved}. Expected {expected}, got {actual}."
        )

    if df.isna().any().any():
        null_counts = df.isna().sum()
        non_zero = null_counts[null_counts > 0].to_dict()
        logger.warning("Detected missing values in raw dataset: %s", non_zero)

    logger.info("Loaded raw dataset from %s with shape %s", resolved, df.shape)
    return df
