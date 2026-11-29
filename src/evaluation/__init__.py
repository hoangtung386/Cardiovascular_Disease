"""Evaluation metrics, calibration diagnostics, and subgroup fairness."""

from __future__ import annotations

from src.evaluation.bootstrap import stratified_bootstrap_ci
from src.evaluation.calibration_metrics import (
    calibration_slope_intercept,
    expected_calibration_error,
    maximum_calibration_error,
    reliability_diagram_data,
)
from src.evaluation.classification import compute_classification_metrics
from src.evaluation.clinical_utility import decision_curve
from src.evaluation.significance import (
    bootstrap_confidence_interval,
    cluster_bootstrap_ci,
    delong_roc_test,
    mcnemar_test,
    nadeau_bengio_corrected_ttest,
    tost_equivalence,
    wilcoxon_signed_rank_test,
)
from src.evaluation.subgroups import (
    assign_subgroup_labels,
    compute_fairness_gaps,
    compute_subgroup_metrics,
    encode_group_pair,
)
from src.evaluation.summary import summarize_repeated_cv_metrics

__all__ = [
    "assign_subgroup_labels",
    "bootstrap_confidence_interval",
    "calibration_slope_intercept",
    "cluster_bootstrap_ci",
    "compute_classification_metrics",
    "compute_fairness_gaps",
    "compute_subgroup_metrics",
    "decision_curve",
    "delong_roc_test",
    "encode_group_pair",
    "expected_calibration_error",
    "maximum_calibration_error",
    "mcnemar_test",
    "nadeau_bengio_corrected_ttest",
    "reliability_diagram_data",
    "stratified_bootstrap_ci",
    "summarize_repeated_cv_metrics",
    "tost_equivalence",
    "wilcoxon_signed_rank_test",
]
