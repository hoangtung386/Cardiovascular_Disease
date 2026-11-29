"""Shared pipeline helpers enforcing holdout isolation for Phases P1-P7."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.data.loader import load_raw_dataset
from src.data.splitter import apply_holdout_split, load_split_manifest
from src.data.variants import build_variant_dataframe

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

    from src.core.config import BenchmarkConfig
    from src.core.types import VariantName


def load_dev_cohort(
    cfg: BenchmarkConfig,
    variant: VariantName,
    *,
    data_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load only the 85% development cohort for ``variant`` (test set stays locked)."""
    df_orig = load_raw_dataset(data_path=data_path, data_config=cfg.base.data)
    df_var = build_variant_dataframe(
        df_orig, variant, thresholds=cfg.thresholds.clean_primary
    )
    manifest = load_split_manifest(cfg.base.splits.manifest_path)
    dev_df, _ = apply_holdout_split(df_var, manifest)
    return dev_df


def load_dev_and_locked_test(
    cfg: BenchmarkConfig,
    variant: VariantName,
    *,
    data_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both dev and locked 15% test cohorts (for final Phase P8 only)."""
    df_orig = load_raw_dataset(data_path=data_path, data_config=cfg.base.data)
    df_var = build_variant_dataframe(
        df_orig, variant, thresholds=cfg.thresholds.clean_primary
    )
    manifest = load_split_manifest(cfg.base.splits.manifest_path)
    return apply_holdout_split(df_var, manifest)
