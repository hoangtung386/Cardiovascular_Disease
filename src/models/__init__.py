"""Model registry and Optuna inner-CV tuning."""

from __future__ import annotations

from src.models.registry import (
    MODEL_FAMILY_MAP,
    build_estimator,
    build_model_pipeline,
    build_monotonic_gbdt,
    fit_and_predict_timed,
    get_model_family,
    transformed_feature_names,
    wrap_with_preprocessing,
)
from src.models.tuning import build_search_space, resolve_best_params, tune_model

__all__ = [
    "MODEL_FAMILY_MAP",
    "build_estimator",
    "build_model_pipeline",
    "build_monotonic_gbdt",
    "build_search_space",
    "fit_and_predict_timed",
    "get_model_family",
    "resolve_best_params",
    "transformed_feature_names",
    "tune_model",
    "wrap_with_preprocessing",
]
