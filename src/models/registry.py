"""Model registry public façade.

Implementation is split by responsibility:

- :mod:`src.models.builders` — un-wrapped estimator factories
- :mod:`src.models.pipeline` — preprocessing binding and timed evaluation
- :mod:`src.models.monotonic` — clinical monotone GBDT
- :mod:`src.models.ensemble` — soft-voting ensembles
- :mod:`src.models.tuning` — shared-budget Optuna tuning
"""

from __future__ import annotations

from src.models.builders import (
    MODEL_FAMILY_MAP,
    build_catboost,
    build_estimator,
    build_lightgbm,
    build_xgboost,
    get_model_family,
)
from src.models.ensemble import SoftVotingEnsemble, build_ensemble_pipeline
from src.models.monotonic import build_monotonic_gbdt, monotonic_constraints_for
from src.models.pipeline import (
    build_model_pipeline,
    fit_and_predict_timed,
    transformed_feature_names,
    wrap_with_preprocessing,
)
from src.models.search_spaces import build_search_space, resolve_best_params
from src.models.tuning import tune_model

__all__ = [
    "MODEL_FAMILY_MAP",
    "SoftVotingEnsemble",
    "build_catboost",
    "build_ensemble_pipeline",
    "build_estimator",
    "build_lightgbm",
    "build_model_pipeline",
    "build_monotonic_gbdt",
    "build_search_space",
    "build_xgboost",
    "fit_and_predict_timed",
    "get_model_family",
    "monotonic_constraints_for",
    "resolve_best_params",
    "transformed_feature_names",
    "tune_model",
    "wrap_with_preprocessing",
]
