"""Model registry, ensembles, monotonic GBDT, and shared-budget tuning."""

from __future__ import annotations

from src.models.registry import (
    MODEL_FAMILY_MAP,
    SoftVotingEnsemble,
    build_ensemble_pipeline,
    build_estimator,
    build_model_pipeline,
    build_monotonic_gbdt,
    build_search_space,
    fit_and_predict_timed,
    get_model_family,
    monotonic_constraints_for,
    resolve_best_params,
    transformed_feature_names,
    tune_model,
    wrap_with_preprocessing,
)

__all__ = [
    "MODEL_FAMILY_MAP",
    "SoftVotingEnsemble",
    "build_ensemble_pipeline",
    "build_estimator",
    "build_model_pipeline",
    "build_monotonic_gbdt",
    "build_search_space",
    "fit_and_predict_timed",
    "get_model_family",
    "monotonic_constraints_for",
    "resolve_best_params",
    "transformed_feature_names",
    "tune_model",
    "wrap_with_preprocessing",
]
