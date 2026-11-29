"""Un-wrapped estimator factories for every benchmark model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

if TYPE_CHECKING:
    from sklearn.base import BaseEstimator

    from src.core.types import ModelFamily

__all__ = [
    "MODEL_FAMILY_MAP",
    "build_catboost",
    "build_estimator",
    "build_lightgbm",
    "build_xgboost",
    "get_model_family",
]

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


def build_xgboost(seed: int, n_jobs: int = 4) -> BaseEstimator:
    """Instantiate the default XGBoost classifier."""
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


def build_lightgbm(
    seed: int,
    monotone_constraints: list[int] | tuple[int, ...] | None = None,
    n_jobs: int = 4,
) -> BaseEstimator:
    """Instantiate the default LightGBM classifier with optional constraints."""
    from lightgbm import LGBMClassifier

    kwargs: dict[str, Any] = {
        "n_estimators": 400,
        "learning_rate": 0.1,
        "random_state": seed,
        "n_jobs": n_jobs,
        "verbose": -1,
    }
    if monotone_constraints is not None:
        kwargs["monotone_constraints"] = list(monotone_constraints)
    return LGBMClassifier(**kwargs)


def build_catboost(seed: int, n_jobs: int = 4) -> BaseEstimator:
    """Instantiate the default CatBoost classifier."""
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
        return build_xgboost(seed, n_jobs=n_jobs)
    if model_name == "lightgbm":
        return build_lightgbm(seed, n_jobs=n_jobs)
    if model_name == "catboost":
        return build_catboost(seed, n_jobs=n_jobs)
    if model_name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=200,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=seed,
        )
    raise ValueError(f"Unsupported model name: {model_name!r}")
