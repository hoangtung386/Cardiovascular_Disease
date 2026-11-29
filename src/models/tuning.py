"""Optuna hyperparameter tuning on grouped inner CV with a shared budget."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import optuna
from sklearn.metrics import log_loss, roc_auc_score

from src.core.constants import TARGET_COL
from src.core.types import to_positive_probs
from src.data.cv import generate_grouped_cv_folds
from src.models.builders import build_estimator, get_model_family
from src.models.pipeline import wrap_with_preprocessing
from src.models.search_spaces import (
    HIDDEN_LAYER_MAP,
    build_search_space,
    resolve_best_params,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd
    from sklearn.base import BaseEstimator

    from src.core.config import TuningConfig
    from src.core.types import FeatureSetType, ScalerType

__all__ = [
    "HIDDEN_LAYER_MAP",
    "build_search_space",
    "resolve_best_params",
    "tune_model",
]


def _score_predictions(y_true: np.ndarray, y_prob: np.ndarray, metric: str) -> float:
    if metric in {"auc", "roc_auc"}:
        return float(roc_auc_score(y_true, y_prob))
    if metric in {"neg_log_loss", "log_loss"}:
        value = float(log_loss(y_true, y_prob, labels=[0, 1]))
        return -value if metric == "neg_log_loss" else value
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
    scaler: ScalerType = "standard",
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
                estimator, feature_set, model_family=family, scaler=scaler
            )
            pipeline.fit(df_train.iloc[tr_idx], y_all[tr_idx])
            y_prob = to_positive_probs(pipeline.predict_proba(df_train.iloc[va_idx]))
            fold_scores.append(_score_predictions(y_all[va_idx], y_prob, metric))
        return float(np.mean(fold_scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=inner_seed)
    study = optuna.create_study(direction=direction, sampler=sampler)
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials)
    wall_time_s = time.perf_counter() - t0

    best_params = resolve_best_params(model_name, study.best_params)
    return {
        "model": model_name,
        "best_params": best_params,
        "raw_best_params": dict(study.best_params),
        "best_score": float(study.best_value),
        "n_trials_requested": n_trials,
        "n_trials_completed": len(study.trials),
        "wall_time_s": float(wall_time_s),
        "study_direction": direction,
        "metric": metric,
        "inner_folds": inner_folds,
        "inner_seed": inner_seed,
        "n_tuning_rows": len(df_train),
    }
