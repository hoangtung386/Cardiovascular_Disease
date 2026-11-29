"""Leakage-free dataset splitting (public façade).

Implementation lives in small focused modules:

- :mod:`src.data.grouping` for feature-hash grouping primitives
- :mod:`src.data.holdout` for the immutable 85/15 manifest
- :mod:`src.data.cv` for grouped cross-validation folds
- :mod:`src.data.partitions` for fit/cal/conf and tuning/eval partitions
"""

from __future__ import annotations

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
from src.data.partitions import (
    TripleSplit,
    TuningSplit,
    split_fit_cal_conf_grouped,
    split_train_calibration_grouped,
    split_tuning_eval_grouped,
)

__all__ = [
    "SplitManifest",
    "TripleSplit",
    "TuningSplit",
    "apply_holdout_split",
    "assert_disjoint_partitions",
    "build_group_strata",
    "compute_feature_hashes",
    "create_locked_holdout_split",
    "generate_grouped_cv_folds",
    "generate_repeated_cv_splits",
    "load_split_manifest",
    "split_fit_cal_conf_grouped",
    "split_train_calibration_grouped",
    "split_tuning_eval_grouped",
    "verify_manifest_hashes",
]
