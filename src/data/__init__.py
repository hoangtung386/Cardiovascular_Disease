"""Dataset loading, variants (RAW/CLEAN), and leakage-free splitting."""

from __future__ import annotations

from src.data.loader import load_raw_dataset, resolve_data_path
from src.data.splitter import (
    SplitManifest,
    apply_holdout_split,
    compute_feature_hashes,
    create_locked_holdout_split,
    generate_grouped_cv_folds,
    generate_repeated_cv_splits,
    load_split_manifest,
    split_train_calibration_grouped,
)
from src.data.variants import (
    CleanThresholds,
    apply_clean_variant,
    apply_conservative_bp_repair,
    apply_raw_variant,
    compute_anomaly_breakdown,
    compute_numeric_summary,
    compute_sensitivity_table,
    get_clean_mask,
)

__all__ = [
    "CleanThresholds",
    "SplitManifest",
    "apply_clean_variant",
    "apply_conservative_bp_repair",
    "apply_holdout_split",
    "apply_raw_variant",
    "compute_anomaly_breakdown",
    "compute_feature_hashes",
    "compute_numeric_summary",
    "compute_sensitivity_table",
    "create_locked_holdout_split",
    "generate_grouped_cv_folds",
    "generate_repeated_cv_splits",
    "get_clean_mask",
    "load_raw_dataset",
    "load_split_manifest",
    "resolve_data_path",
    "split_train_calibration_grouped",
]
