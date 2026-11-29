"""Clinical feature engineering public façade.

Implementation lives in :mod:`src.features.clinical` (row-wise features) and
:mod:`src.features.preprocessing` (fold-safe sklearn pipelines).
"""

from __future__ import annotations

from src.features.clinical import (
    ClinicalFeatureEngineer,
    compute_bp_stage,
    compute_hypotension_flag,
)
from src.features.preprocessing import build_preprocessing_pipeline

__all__ = [
    "ClinicalFeatureEngineer",
    "build_preprocessing_pipeline",
    "compute_bp_stage",
    "compute_hypotension_flag",
]
