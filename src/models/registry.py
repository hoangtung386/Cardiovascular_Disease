"""Model registry, preprocessing binding, monotonic GBDT, and timed evaluation."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.core.types import to_positive_probs
from src.features.engineering import build_preprocessing_pipeline

if TYPE_CHECKING:
    import pandas as pd
    from numpy.typing import ArrayLike, NDArray
    from sklearn.base import BaseEstimator

    from src.core.types import FeatureSetType, ModelFamily

MODEL_FAMILY_MAP: dict[str, ModelFamily] = {
    "logistic_regression": "linear",
    "random_forest": "tree",
    "extra_trees": "tree",
    "xgboost": "tree",
    "lightgbm": "tree",
    "catboost": "tree",
    "mlp": "linear",
}


def get_model_family(model_name: str) -> ModelFamily:
    """Return the preprocessing family (``'linear'`` or ``'tree'``) for a model."""
    if model_name not in MODEL_FAMILY_MAP:
        raise ValueError(f"Unknown model name: {model_name!r}")
    return MODEL_FAMILY_MAP[model_name]


def wrap_with_preprocessing(
    estimator: BaseEstimator,
    feature_set: FeatureSetType,
    *,
    model_family: ModelFamily = "linear",
) -> Pipeline:
    """Attach the fold-safe preprocessing pipeline in front of a classifier."""
    prep = build_preprocessing_pipeline(
        feature_set=feature_set, model_family=model_family
    )
    return Pipeline(steps=[("prep", prep), ("clf", estimator)])


def _build_xgboost(seed: int, n_jobs: int = 4) -> BaseEstimator:
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.1,
        subsample=1.0,
        eval_metric="logloss",
        n_jobs=n_jobs,
        random_state=seed,
    )


def _build_lightgbm(
    seed: int,
    monotone_constraints: list[int] | None = None,
    n_jobs: int = 4,
) -> BaseEstimator:
    from lightgbm import LGBMClassifier

    kwargs: dict[str, Any] = {
        "n_estimators": 400,
        "learning_rate": 0.1,
        "random_state": seed,
        "n_jobs": n_jobs,
        "verbose": -1,
    }
    if monotone_constraints is not None:
        kwargs["monotone_constraints"] = monotone_constraints
    return LGBMClassifier(**kwargs)


def _build_catboost(seed: int, n_jobs: int = 4) -> BaseEstimator:
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=400,
        learning_rate=0.1,
        random_seed=seed,
        thread_count=n_jobs,
        verbose=False,
    )


def build_estimator(
    model_name: str,
    *,
    seed: int = 42,
    n_jobs: int = 4,
) -> BaseEstimator:
    """Instantiate a single un-wrapped classifier by canonical registry name."""
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=seed)
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=400, n_jobs=n_jobs, random_state=seed
        )
    if model_name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=400, n_jobs=n_jobs, random_state=seed)
    if model_name == "xgboost":
        return _build_xgboost(seed, n_jobs=n_jobs)
    if model_name == "lightgbm":
        return _build_lightgbm(seed, n_jobs=n_jobs)
    if model_name == "catboost":
        return _build_catboost(seed, n_jobs=n_jobs)
    if model_name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=200,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=seed,
        )
    raise ValueError(f"Unsupported model name: {model_name!r}")


def build_model_pipeline(
    model_name: str,
    feature_set: FeatureSetType = "engineered",
    *,
    seed: int = 42,
    model_family: ModelFamily | None = None,
    clf_params: dict[str, Any] | None = None,
    n_jobs: int = 4,
) -> Pipeline:
    """Build a complete fold-safe Pipeline for ``model_name``."""
    family = model_family or get_model_family(model_name)
    estimator = build_estimator(model_name, seed=seed, n_jobs=n_jobs)
    if clf_params:
        estimator.set_params(**clf_params)
    return wrap_with_preprocessing(estimator, feature_set, model_family=family)


def transformed_feature_names(
    feature_set: FeatureSetType,
    X_sample: pd.DataFrame,
    *,
    model_family: ModelFamily = "tree",
) -> list[str]:
    """Return the post-preprocessing column order used by models."""
    prep = build_preprocessing_pipeline(
        feature_set=feature_set, model_family=model_family
    )
    prep.fit(X_sample)
    return list(prep.get_feature_names_out())


def build_monotonic_gbdt(
    feature_names: list[str],
    *,
    increasing: list[str] | tuple[str, ...],
    decreasing: list[str] | tuple[str, ...],
    feature_set: FeatureSetType = "engineered",
    seed: int = 42,
    n_jobs: int = 4,
) -> Pipeline:
    """Build a LightGBM pipeline with clinical monotone constraints (C3-A).

    Uses ``model_family="tree"`` so ordinal columns (``cholesterol``, ``gluc``,
    ``bp_stage``) stay intact as numeric columns and align 1-to-1 with
    ``feature_names``.
    """
    up = set(increasing)
    down = set(decreasing)
    constraints = [
        1 if name in up else (-1 if name in down else 0) for name in feature_names
    ]
    estimator = _build_lightgbm(seed, monotone_constraints=constraints, n_jobs=n_jobs)
    return wrap_with_preprocessing(estimator, feature_set, model_family="tree")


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
