"""Shared pipeline helpers enforcing holdout isolation for Phases P1-P8."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from src.data.loader import load_raw_dataset
from src.data.splitter import (
    apply_holdout_split,
    compute_feature_hashes,
    load_split_manifest,
    split_fit_cal_conf_grouped,
)
from src.data.variants import build_variant_dataframe

if TYPE_CHECKING:
    import pandas as pd

    from src.core.config import BenchmarkConfig, CleanThresholds
    from src.core.types import VariantName

__all__ = [
    "assert_cal_conf_disjoint",
    "assert_holdout_available",
    "load_dev_and_locked_test",
    "load_dev_cohort",
    "split_fit_cal_conf",
    "variant_threshold_map",
]


def assert_holdout_available(cfg: BenchmarkConfig) -> None:
    """Prevent reusing or relocking a final test set after P8 has started."""
    p8_dir = Path(cfg.base.outputs.p8_dir)
    if (
        (p8_dir / ".holdout_started").exists()
        or (p8_dir / "p8_holdout_summary.json").exists()
        or any(p8_dir.glob("p8_*"))
    ):
        raise RuntimeError(
            "The locked holdout has already been consumed or a P8 run was started; "
            "do not rerun P0/P8 or replace the split manifest."
        )


def variant_threshold_map(cfg: BenchmarkConfig) -> dict[str, CleanThresholds]:
    """Map every configured sensitivity variant name to its threshold spec."""
    mapping: dict[str, CleanThresholds] = {
        spec.name: spec for spec in cfg.thresholds.sensitivity_variants
    }
    mapping.setdefault("CLEAN", cfg.thresholds.clean_primary)
    return mapping


def _build_variant(
    cfg: BenchmarkConfig,
    variant: VariantName,
    data_path: str | Path | None,
) -> pd.DataFrame:
    df_orig = load_raw_dataset(data_path=data_path, data_config=cfg.base.data)
    return build_variant_dataframe(
        df_orig,
        variant,
        thresholds=cfg.thresholds.clean_primary,
        sensitivity_variants=variant_threshold_map(cfg),
    )


def load_dev_cohort(
    cfg: BenchmarkConfig,
    variant: VariantName,
    *,
    data_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load only the 85% development cohort for ``variant`` (test set stays locked)."""
    df_variant = _build_variant(cfg, variant, data_path)
    manifest = load_split_manifest(cfg.base.splits.manifest_path)
    dev_df, _ = apply_holdout_split(df_variant, manifest)
    return dev_df


def load_dev_and_locked_test(
    cfg: BenchmarkConfig,
    variant: VariantName,
    *,
    data_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both dev and locked 15% test cohorts (for final Phase P8 only)."""
    df_variant = _build_variant(cfg, variant, data_path)
    manifest = load_split_manifest(cfg.base.splits.manifest_path)
    return apply_holdout_split(df_variant, manifest)


def split_fit_cal_conf(
    df_train: pd.DataFrame,
    cfg: BenchmarkConfig,
    *,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a training fold into group-hash-disjoint fit/cal/conf frames."""
    triple = split_fit_cal_conf_grouped(
        df_train,
        cal_fraction=cfg.base.splits.cal_fraction_within_train,
        conf_fraction=cfg.base.splits.conf_fraction_within_train,
        seed=seed,
    )
    return (
        df_train.iloc[triple.fit_idx].reset_index(drop=True),
        df_train.iloc[triple.cal_idx].reset_index(drop=True),
        df_train.iloc[triple.conf_idx].reset_index(drop=True),
    )


def assert_cal_conf_disjoint(
    cal_df: pd.DataFrame,
    conf_df: pd.DataFrame,
    *,
    enabled: bool,
) -> None:
    """Defense-in-depth check that calibration and conformal rows never overlap.

    The splitter already enforces this; the strict flag exists so reviewers can
    trace exactly where the invariant is re-asserted before fitting a calibrator.
    """
    if not enabled:
        return
    cal_hashes = set(compute_feature_hashes(cal_df).tolist())
    conf_hashes = set(compute_feature_hashes(conf_df).tolist())
    if cal_hashes & conf_hashes:
        raise AssertionError(
            "Calibration and conformal-quantile cohorts share feature hashes."
        )
