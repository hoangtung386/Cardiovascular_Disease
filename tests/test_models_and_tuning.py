"""Unit tests for model registry, monotonic constraints, and Optuna tuning."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.registry import (
    build_estimator,
    build_model_pipeline,
    build_monotonic_gbdt,
    fit_and_predict_timed,
    transformed_feature_names,
)
from src.models.tuning import tune_model


def _synthetic_cohort(n: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ap_hi = rng.integers(95, 175, size=n)
    ap_lo = np.minimum(ap_hi - 20, rng.integers(60, 105, size=n))
    age_days = rng.integers(14000, 23500, size=n)
    chol = rng.integers(1, 4, size=n)
    logit = 0.04 * (ap_hi - 125) + 0.35 * (chol - 1)
    prob = 1.0 / (1.0 + np.exp(-logit))
    cardio = (rng.uniform(0, 1, size=n) < prob).astype(np.int64)
    return pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "age": age_days,
            "gender": rng.integers(1, 3, size=n),
            "height": rng.integers(150, 190, size=n),
            "weight": rng.uniform(50.0, 105.0, size=n),
            "ap_hi": ap_hi,
            "ap_lo": ap_lo,
            "cholesterol": chol,
            "gluc": rng.integers(1, 4, size=n),
            "smoke": rng.integers(0, 2, size=n),
            "alco": rng.integers(0, 2, size=n),
            "active": rng.integers(0, 2, size=n),
            "cardio": cardio,
        }
    )


def test_monotonic_gbdt_assigns_expected_constraints() -> None:
    """Ensure C3-A monotone_constraints vector maps +1/-1 to exact feature indices."""
    df = _synthetic_cohort(60)
    increasing = [
        "ap_hi",
        "ap_lo",
        "age_years",
        "cholesterol",
        "gluc",
        "bmi",
        "map_bp",
        "pulse_pressure",
    ]
    decreasing = ["active"]

    feat_names = transformed_feature_names("engineered", df, model_family="tree")
    pipe = build_monotonic_gbdt(
        feat_names,
        increasing=increasing,
        decreasing=decreasing,
        feature_set="engineered",
        seed=42,
    )
    constraints = pipe.named_steps["clf"].get_params()["monotone_constraints"]
    assert len(constraints) == len(feat_names)
    for name in increasing:
        assert constraints[feat_names.index(name)] == 1, f"{name} must be +1"
    for name in decreasing:
        assert constraints[feat_names.index(name)] == -1, f"{name} must be -1"

    probs, tr_t, inf_t = fit_and_predict_timed(
        pipe, df.iloc[:45], df["cardio"].iloc[:45], df.iloc[45:]
    )
    assert probs.shape == (15,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert tr_t >= 0.0
    assert inf_t >= 0.0


def test_tune_model_is_deterministic_and_params_are_applicable() -> None:
    """Verify Optuna tuning repeats identically and resolved params fit cleanly."""
    df = _synthetic_cohort(120, seed=11)
    res1 = tune_model(
        "logistic_regression",
        df,
        feature_set="engineered",
        n_trials=4,
        inner_folds=3,
        inner_seed=42,
    )
    res2 = tune_model(
        "logistic_regression",
        df,
        feature_set="engineered",
        n_trials=4,
        inner_folds=3,
        inner_seed=42,
    )
    assert res1["best_params"] == res2["best_params"]
    assert res1["best_score"] == res2["best_score"]

    est = build_estimator("logistic_regression", seed=42)
    est.set_params(**res1["best_params"])
    pipe = build_model_pipeline("logistic_regression", "engineered", seed=42)
    pipe.named_steps["clf"].set_params(**res1["best_params"])
    pipe.fit(df, df["cardio"].to_numpy())
