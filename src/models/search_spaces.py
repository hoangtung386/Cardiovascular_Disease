"""Optuna search spaces with an identical budget for every model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import optuna

__all__ = ["HIDDEN_LAYER_MAP", "build_search_space", "resolve_best_params"]

HIDDEN_LAYER_MAP: dict[str, tuple[int, ...]] = {
    "64": (64,),
    "64_32": (64, 32),
    "128_64": (128, 64),
}


def build_search_space(model_name: str, trial: optuna.Trial) -> dict[str, Any]:
    """Sample trial hyperparameters and return resolved classifier kwargs."""
    if model_name == "logistic_regression":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}

    if model_name in {"random_forest", "extra_trees"}:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", 0.3, 0.5]
            ),
        }

    if model_name == "xgboost":
        return {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 200, 800),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_float(
                "min_child_weight", 1.0, 20.0, log=True
            ),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }

    if model_name == "lightgbm":
        return {
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 200, 800),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }

    if model_name == "catboost":
        return {
            "depth": trial.suggest_int("depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "iterations": trial.suggest_int("iterations", 200, 800),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
        }

    if model_name == "mlp":
        hidden_choice = str(
            trial.suggest_categorical("hidden_layer_sizes", ["64", "64_32", "128_64"])
        )
        return {
            "hidden_layer_sizes": HIDDEN_LAYER_MAP[hidden_choice],
            "alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
            "learning_rate_init": trial.suggest_float(
                "learning_rate_init", 1e-4, 1e-2, log=True
            ),
        }

    return {}


def resolve_best_params(
    model_name: str,
    raw_study_params: dict[str, Any],
) -> dict[str, Any]:
    """Convert Optuna ``study.best_params`` to ``estimator.set_params`` kwargs."""
    resolved = dict(raw_study_params)
    if model_name == "mlp" and "hidden_layer_sizes" in resolved:
        choice = resolved["hidden_layer_sizes"]
        if isinstance(choice, str):
            resolved["hidden_layer_sizes"] = HIDDEN_LAYER_MAP[choice]
    return resolved
