"""Fold-safe model pipelines and timed fitting/evaluation."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.pipeline import Pipeline

from src.core.types import to_positive_probs
from src.features.preprocessing import build_preprocessing_pipeline
from src.models.builders import MODEL_FAMILY_MAP, build_estimator, get_model_family

if TYPE_CHECKING:
    import pandas as pd
    from numpy.typing import ArrayLike, NDArray
    from sklearn.base import BaseEstimator

    from src.core.types import FeatureSetType, ModelFamily, ScalerType

__all__ = [
    "MODEL_FAMILY_MAP",
    "build_model_pipeline",
    "fit_and_predict_timed",
    "get_model_family",
    "transformed_feature_names",
    "wrap_with_preprocessing",
]


def wrap_with_preprocessing(
    estimator: BaseEstimator,
    feature_set: FeatureSetType,
    *,
    model_family: ModelFamily = "linear",
    scaler: ScalerType = "standard",
) -> Pipeline:
    """Attach the fold-safe preprocessing pipeline in front of a classifier."""
    prep = build_preprocessing_pipeline(
        feature_set=feature_set, model_family=model_family, scaler=scaler
    )
    return Pipeline(steps=[("prep", prep), ("clf", estimator)])


def build_model_pipeline(
    model_name: str,
    feature_set: FeatureSetType = "engineered",
    *,
    seed: int = 42,
    model_family: ModelFamily | None = None,
    clf_params: dict[str, Any] | None = None,
    n_jobs: int = 4,
    scaler: ScalerType = "standard",
) -> Pipeline:
    """Build a complete fold-safe Pipeline for ``model_name``."""
    family = model_family or get_model_family(model_name)
    estimator = build_estimator(model_name, seed=seed, n_jobs=n_jobs)
    if clf_params:
        estimator.set_params(**clf_params)
    return wrap_with_preprocessing(
        estimator, feature_set, model_family=family, scaler=scaler
    )


def transformed_feature_names(
    feature_set: FeatureSetType,
    X_sample: pd.DataFrame,
    *,
    model_family: ModelFamily = "tree",
    scaler: ScalerType = "standard",
) -> list[str]:
    """Return the post-preprocessing column order used by models."""
    prep = build_preprocessing_pipeline(
        feature_set=feature_set, model_family=model_family, scaler=scaler
    )
    prep.fit(X_sample)
    return list(prep.get_feature_names_out())


def fit_and_predict_timed(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: ArrayLike,
    X_eval: pd.DataFrame,
    *,
    sample_weight: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], float, float]:
    """Fit ``pipeline`` and predict positive-class probabilities with timing."""
    t0 = time.perf_counter()
    if sample_weight is not None:
        pipeline.fit(X_train, y_train, clf__sample_weight=sample_weight)
    else:
        pipeline.fit(X_train, y_train)
    train_time_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    probs = to_positive_probs(pipeline.predict_proba(X_eval))
    infer_time_s = time.perf_counter() - t1

    return np.asarray(probs, dtype=np.float64), float(train_time_s), float(infer_time_s)
