"""Dataset loading, variants, auditing, and leakage-free splitting."""

from __future__ import annotations

from src.data.audit import (
    compute_anomaly_breakdown,
    compute_numeric_summary,
    compute_sensitivity_table,
    compute_variant_summary,
)
from src.data.cv import generate_grouped_cv_folds, generate_repeated_cv_splits
from src.data.grouping import (
    assert_disjoint_partitions,
    build_group_strata,
    compute_feature_hashes,
)
from src.data.holdout import (
    SplitManifest,
    apply_holdout_split,
    create_locked_holdout_split,
    load_split_manifest,
    verify_manifest_hashes,
)
from src.data.loader import load_raw_dataset, resolve_data_path
from src.data.partitions import (
    TripleSplit,
    TuningSplit,
    split_fit_cal_conf_grouped,
    split_train_calibration_grouped,
    split_tuning_eval_grouped,
)
from src.data.variants import (
    CleanThresholds,
    apply_clean_variant,
    apply_conservative_bp_repair,
    apply_raw_variant,
    build_variant_dataframe,
    get_clean_mask,
    resolve_quantile_bounds,
)

__all__ = [
    "CleanThresholds",
    "SplitManifest",
    "TripleSplit",
    "TuningSplit",
    "apply_clean_variant",
    "apply_conservative_bp_repair",
    "apply_holdout_split",
    "apply_raw_variant",
    "assert_disjoint_partitions",
    "build_group_strata",
    "build_variant_dataframe",
    "compute_anomaly_breakdown",
    "compute_feature_hashes",
    "compute_numeric_summary",
    "compute_sensitivity_table",
    "compute_variant_summary",
    "create_locked_holdout_split",
    "generate_grouped_cv_folds",
    "generate_repeated_cv_splits",
    "get_clean_mask",
    "load_raw_dataset",
    "load_split_manifest",
    "resolve_data_path",
    "resolve_quantile_bounds",
    "split_fit_cal_conf_grouped",
    "split_train_calibration_grouped",
    "split_tuning_eval_grouped",
    "verify_manifest_hashes",
]
