"""Evaluation metrics, paired significance tests, and subgroup fairness."""

from __future__ import annotations

from src.evaluation.metrics import (
    compute_classification_metrics,
    expected_calibration_error,
    reliability_diagram_data,
    summarize_repeated_cv_metrics,
)
from src.evaluation.significance import (
    bootstrap_confidence_interval,
    nadeau_bengio_corrected_ttest,
    wilcoxon_signed_rank_test,
)
from src.evaluation.subgroups import (
    assign_subgroup_labels,
    compute_fairness_gaps,
    compute_subgroup_metrics,
    encode_group_pair,
)

__all__ = [
    "assign_subgroup_labels",
    "bootstrap_confidence_interval",
    "compute_classification_metrics",
    "compute_fairness_gaps",
    "compute_subgroup_metrics",
    "encode_group_pair",
    "expected_calibration_error",
    "nadeau_bengio_corrected_ttest",
    "reliability_diagram_data",
    "summarize_repeated_cv_metrics",
    "wilcoxon_signed_rank_test",
]
