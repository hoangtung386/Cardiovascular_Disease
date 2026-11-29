"""Unit tests for RAW/CLEAN dataset variants and unified config validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.core.config import load_benchmark_config
from src.data.variants import CleanThresholds, compute_anomaly_breakdown

if TYPE_CHECKING:
    import pandas as pd

EXPECTED_ORIGINAL_ROWS = 70000
EXPECTED_ORIGINAL_COLS = 13
EXPECTED_RAW_DEDUP_ROWS = 69976
EXPECTED_CLEAN_ROWS = 68584
EXPECTED_EXACT_DUPS_NO_ID = 24
EXPECTED_CONFLICT_GROUPS = 17
EXPECTED_BP_LT_COUNT = 1234


def test_raw_variant_deduplication_and_schema(
    raw_original_df: pd.DataFrame,
    raw_dedup_df: pd.DataFrame,
) -> None:
    """Verify exact non-id duplicate count and age_years creation."""
    assert raw_original_df.shape == (EXPECTED_ORIGINAL_ROWS, EXPECTED_ORIGINAL_COLS)
    assert len(raw_dedup_df) == EXPECTED_RAW_DEDUP_ROWS
    assert "age_years" in raw_dedup_df.columns
    assert raw_dedup_df["age_years"].between(29.0, 66.0).all()


def test_clean_variant_plausibility_invariants(clean_df: pd.DataFrame) -> None:
    """Verify CLEAN rows strictly satisfy all physiological bounds."""
    thresholds = CleanThresholds()
    assert len(clean_df) == EXPECTED_CLEAN_ROWS
    assert clean_df["ap_hi"].between(thresholds.ap_hi_min, thresholds.ap_hi_max).all()
    assert clean_df["ap_lo"].between(thresholds.ap_lo_min, thresholds.ap_lo_max).all()
    assert (clean_df["ap_hi"] > clean_df["ap_lo"]).all()
    assert (
        (clean_df["ap_hi"] - clean_df["ap_lo"]) >= thresholds.min_pulse_pressure
    ).all()
    assert (
        clean_df["height"].between(thresholds.height_min, thresholds.height_max).all()
    )
    assert (
        clean_df["weight"].between(thresholds.weight_min, thresholds.weight_max).all()
    )


def test_anomaly_breakdown_counts(raw_original_df: pd.DataFrame) -> None:
    """Verify anomaly audit captures duplicates and mutually exclusive BP errors."""
    summary = compute_anomaly_breakdown(raw_original_df)

    assert summary["exact_duplicates_with_id"] == 0
    assert summary["exact_duplicates_without_id"] == EXPECTED_EXACT_DUPS_NO_ID
    assert summary["conflicting_label_feature_groups"] == EXPECTED_CONFLICT_GROUPS
    assert summary["ap_hi_lt_ap_lo_total"] == EXPECTED_BP_LT_COUNT
    assert sum(summary["ap_hi_lt_ap_lo_breakdown"].values()) == EXPECTED_BP_LT_COUNT


def test_benchmark_config_loads_cleanly() -> None:
    """Verify unified BenchmarkConfig parses and validates all YAML files."""
    cfg = load_benchmark_config("configs")
    assert cfg.base.splits.n_folds == 5
    assert cfg.base.splits.cal_fraction_within_train == 0.25
    assert len(cfg.models.enabled_model_names()) == 7
    assert cfg.conformal.coverage_targets == (0.9, 0.95)
