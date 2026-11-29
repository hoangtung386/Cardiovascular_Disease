"""Soft-voting ensembles over heterogeneous fold-safe pipelines."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from src.core.types import to_binary_prob_matrix
from src.models.builders import get_model_family
from src.models.pipeline import build_model_pipeline

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

    from src.core.types import FeatureSetType, ScalerType

__all__ = ["SoftVotingEnsemble", "build_ensemble_pipeline"]


class SoftVotingEnsemble(BaseEstimator, ClassifierMixin):
    """Average predicted probabilities of heterogeneous fitted pipelines.

    Each member is a full sklearn ``Pipeline`` (preprocessing + classifier); the
    ensemble never refits preprocessing on evaluation rows.
    """

    def __init__(
        self,
        estimators: list[tuple[str, BaseEstimator]],
        weights: Sequence[float] | None = None,
    ) -> None:
        self.estimators = estimators
        self.weights = weights

    def fit(self, X: Any, y: ArrayLike) -> SoftVotingEnsemble:
        """Fit every member pipeline on the training fold only."""
        self.classes_ = np.unique(np.asarray(y))
        self.fitted_ = [(name, clone(est).fit(X, y)) for name, est in self.estimators]
        return self

    def predict_proba(self, X: Any) -> NDArray[np.float64]:
        """Return the weighted mean of member positive-class probabilities."""
        if not hasattr(self, "fitted_"):
            raise RuntimeError("SoftVotingEnsemble must be fitted before use.")
        probs = np.zeros((len(X), 2), dtype=np.float64)
        total = 0.0
        for index, (_, estimator) in enumerate(self.fitted_):
            weight = 1.0 if self.weights is None else float(self.weights[index])
            probs += weight * to_binary_prob_matrix(estimator.predict_proba(X))
            total += weight
        if total <= 0.0:
            raise ValueError("Ensemble weights must sum to a positive value.")
        return probs / total

    def predict(self, X: Any) -> NDArray[np.int64]:
        """Return hard labels at the 0.5 threshold."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)


def build_ensemble_pipeline(
    members: Sequence[str],
    feature_set: FeatureSetType,
    *,
    seed: int = 42,
    params_by_model: dict[str, dict[str, Any]] | None = None,
    weights: Sequence[float] | None = None,
    n_jobs: int = 4,
    scaler: ScalerType = "standard",
) -> SoftVotingEnsemble:
    """Build a soft-voting ensemble of named pipelines with per-member params."""
    params_by_model = params_by_model or {}
    estimators: list[tuple[str, BaseEstimator]] = [
        (
            name,
            build_model_pipeline(
                name,
                feature_set,
                seed=seed,
                model_family=get_model_family(name),
                clf_params=params_by_model.get(name),
                n_jobs=n_jobs,
                scaler=scaler,
            ),
        )
        for name in members
    ]
    return SoftVotingEnsemble(estimators, weights=weights)
