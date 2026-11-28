"""Data loading, variant construction, splitting, and P0 audit modules."""

from src.data.loader import load_raw_dataset, resolve_data_path
from src.data.splitter import (
    apply_holdout_split,
    compute_feature_hashes,
    create_locked_holdout_split,
    generate_repeated_cv_splits,
    load_split_manifest,
)
from src.data.variants import (
    CleanThresholds,
    apply_clean_variant,
    apply_raw_variant,
    compute_anomaly_breakdown,
)

__all__ = [
    "CleanThresholds",
    "apply_clean_variant",
    "apply_holdout_split",
    "apply_raw_variant",
    "compute_anomaly_breakdown",
    "compute_feature_hashes",
    "create_locked_holdout_split",
    "generate_repeated_cv_splits",
    "load_raw_dataset",
    "load_split_manifest",
    "resolve_data_path",
]
