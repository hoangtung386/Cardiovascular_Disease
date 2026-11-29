"""Optuna hyperparameter tuning on grouped inner CV with a shared budget."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import optuna
from sklearn.metrics import log_loss, roc_auc_score

from src.core.constants import TARGET_COL
from src.core.types import to_positive_probs
from src.data.splitter import generate_grouped_cv_folds
from src.models.registry import (
    build_estimator,
    get_model_family,
    wrap_with_preprocessing,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd
    from sklearn.base import BaseEstimator

    from src.core.config import TuningConfig
    from src.core.types import FeatureSetType

_HIDDEN_LAYER_MAP: dict[str, tuple[int, ...]] = {
    "64": (64,),
    "64_32": (64, 32),
    "128_64": (128, 64),
}


def build_search_space(
    model_name: str,
    trial: optuna.Trial,
) -> dict[str, Any]:
    """Sample trial hyperparameters and return resolved classifier kwargs."""
    if model_name == "logistic_regression":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}
    if model_name in {"random_forest", "extra_trees"}:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600),
            "max_depth": trial.suggest_int("max_depth", 3, 16),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        }
    if model_name in {"xgboost", "lightgbm"}:
        return {
            "learning_rate": trial.suggest_float("lr", 1e-2, 3e-1, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "n_estimators": trial.suggest_int("n_estimators", 200, 600),
        }
    if model_name == "catboost":
        return {
            "learning_rate": trial.suggest_float("lr", 1e-2, 3e-1, log=True),
            "depth": trial.suggest_int("depth", 3, 8),
            "iterations": trial.suggest_int("iterations", 200, 600),
        }
    if model_name == "mlp":
        hidden_choice = str(
            trial.suggest_categorical("hidden_layer_sizes", ["64", "64_32", "128_64"])
        )
        return {
            "hidden_layer_sizes": _HIDDEN_LAYER_MAP[hidden_choice],
            "alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
        }
    return {}


def resolve_best_params(
    model_name: str,
    raw_study_params: dict[str, Any],
) -> dict[str, Any]:
    """Convert Optuna ``study.best_params`` to ``estimator.set_params`` kwargs."""
    resolved = dict(raw_study_params)
    if model_name in {"xgboost", "lightgbm", "catboost"} and "lr" in resolved:
        resolved["learning_rate"] = resolved.pop("lr")
    if model_name == "mlp" and "hidden_layer_sizes" in resolved:
        choice = resolved["hidden_layer_sizes"]
        if isinstance(choice, str):
            resolved["hidden_layer_sizes"] = _HIDDEN_LAYER_MAP[choice]
    return resolved


def _score_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str,
) -> float:
    if metric in {"auc", "roc_auc"}:
        return float(roc_auc_score(y_true, y_prob))
    if metric in {"neg_log_loss", "log_loss"}:
        val = float(log_loss(y_true, y_prob, labels=[0, 1]))
        return -val if metric == "neg_log_loss" else val
    raise ValueError(f"Unsupported tuning metric: {metric!r}")


def tune_model(
    model_name: str,
    df_train: pd.DataFrame,
    *,
    feature_set: FeatureSetType,
    build_estimator_fn: Callable[[], BaseEstimator] | None = None,
    tuning_config: TuningConfig | None = None,
    n_trials: int = 20,
    inner_folds: int = 5,
    inner_seed: int = 42,
    metric: str = "roc_auc",
    direction: Literal["minimize", "maximize"] = "maximize",
) -> dict[str, Any]:
    """Tune one model on feature-hash-grouped inner CV and return resolved params."""
    if tuning_config is not None:
        n_trials = tuning_config.n_trials
        inner_folds = tuning_config.inner_folds
        inner_seed = tuning_config.inner_seeds[0]
        metric = tuning_config.metric
        direction = cast("Literal['minimize', 'maximize']", tuning_config.direction)

    factory = build_estimator_fn or (
        lambda: build_estimator(model_name, seed=inner_seed)
    )
    family = get_model_family(model_name)
    folds = generate_grouped_cv_folds(df_train, n_splits=inner_folds, seed=inner_seed)
    y_all = df_train[TARGET_COL].to_numpy(dtype=np.int64)

    def objective(trial: optuna.Trial) -> float:
        clf_params = build_search_space(model_name, trial)
        fold_scores: list[float] = []
        for tr_idx, va_idx in folds:
            estimator = factory()
            if clf_params:
                estimator.set_params(**clf_params)
            pipeline = wrap_with_preprocessing(
                estimator, feature_set, model_family=family
            )
            X_tr = df_train.iloc[tr_idx]
            y_tr = y_all[tr_idx]
            X_va = df_train.iloc[va_idx]
            y_va = y_all[va_idx]
            pipeline.fit(X_tr, y_tr)
            y_prob = to_positive_probs(pipeline.predict_proba(X_va))
            fold_scores.append(_score_predictions(y_va, y_prob, metric))
        return float(np.mean(fold_scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=inner_seed)
    study = optuna.create_study(direction=direction, sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    best_params = resolve_best_params(model_name, study.best_params)
    return {
        "model": model_name,
        "best_params": best_params,
        "raw_best_params": dict(study.best_params),
        "best_score": float(study.best_value),
        "n_trials": n_trials,
        "inner_folds": inner_folds,
        "inner_seed": inner_seed,
    }
