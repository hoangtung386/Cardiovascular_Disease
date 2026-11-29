"""Clinical monotone-constrained gradient boosting (C3-A)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.core.constants import monotonic_constraints_for
from src.features.preprocessing import build_preprocessing_pipeline
from src.models.builders import build_lightgbm

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

    from src.core.types import FeatureSetType

__all__ = ["build_monotonic_gbdt", "monotonic_constraints_for"]


def build_monotonic_gbdt(
    feature_set: FeatureSetType = "engineered",
    *,
    seed: int = 42,
    n_jobs: int = 4,
    clf_params: dict[str, object] | None = None,
) -> Pipeline:
    """Build a LightGBM pipeline with clinical monotone constraints (C3-A).

    Constraints are derived from :data:`src.core.constants.MONOTONIC_CONSTRAINTS`
    and aligned with the feature set's column order. Missing directions raise
    ``ValueError`` (fail-fast) rather than silently leaving a feature unconstrained.
    """
    from sklearn.pipeline import Pipeline

    constraints = monotonic_constraints_for(feature_set)
    estimator = build_lightgbm(
        seed, monotone_constraints=list(constraints), n_jobs=n_jobs
    )
    if clf_params:
        estimator.set_params(**clf_params)
    prep = build_preprocessing_pipeline(feature_set=feature_set, model_family="tree")
    return Pipeline(steps=[("prep", prep), ("clf", estimator)])
