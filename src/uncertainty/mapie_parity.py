"""Cross-check from-scratch split conformal results against MAPIE."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from src.uncertainty.conformal import (
    calibrate_quantile,
    conformal_predict_sets,
    evaluate_prediction_sets,
    normalize_prob_matrix,
    validate_class_indices,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from sklearn.base import BaseEstimator

    from src.core.types import ConformalMethod

__all__ = ["cross_check_with_mapie"]


def cross_check_with_mapie(
    estimator: BaseEstimator,
    X_cal: Any,
    y_cal: ArrayLike,
    X_test: Any,
    y_test: ArrayLike,
    *,
    method: ConformalMethod = "LAC",
    alpha: float = 0.1,
    seed: int = 42,
) -> dict[str, float]:
    """Cross-check from-scratch split conformal results against MAPIE."""
    from mapie.classification import SplitConformalClassifier

    y_cal_arr = validate_class_indices(y_cal)
    y_test_arr = validate_class_indices(y_test)
    prob_cal = normalize_prob_matrix(estimator.predict_proba(X_cal))
    prob_test = normalize_prob_matrix(estimator.predict_proba(X_test))

    randomized = method == "APS"
    q_hat = calibrate_quantile(
        y_cal_arr,
        prob_cal,
        method=method,
        alpha=alpha,
        randomized=randomized,
        seed=seed,
    )
    ours_sets = conformal_predict_sets(
        prob_test,
        q_hat=q_hat,
        method=method,
        randomized=randomized,
        allow_empty=(method == "APS"),
        seed=seed,
    )
    ours_metrics = evaluate_prediction_sets(y_test_arr, ours_sets)

    score_name = "lac" if method == "LAC" else "aps"
    mapie_clf = SplitConformalClassifier(
        estimator=estimator,
        confidence_level=1.0 - alpha,
        conformity_score=score_name,
        prefit=True,
        random_state=seed,
    ).conformalize(X_cal, y_cal_arr)

    predict_params = {"include_last_label": "randomized"} if method == "APS" else None
    _, mapie_ps = mapie_clf.predict_set(X_test, conformity_score_params=predict_params)
    mapie_bool = mapie_ps[:, :, 0]
    mapie_sets = [
        {c for c in range(mapie_bool.shape[1]) if bool(mapie_bool[i, c])}
        for i in range(mapie_bool.shape[0])
    ]
    mapie_metrics = evaluate_prediction_sets(y_test_arr, mapie_sets)

    mapie_q = float(
        mapie_clf._mapie_classifier.conformity_score_function_.quantiles_[0]
    )
    exact_match = float(
        np.mean([ours_sets[i] == mapie_sets[i] for i in range(len(ours_sets))])
    )
    return {
        "ours_q_hat": q_hat,
        "mapie_q_hat": mapie_q,
        "q_hat_abs_diff": abs(q_hat - mapie_q),
        "ours_coverage": ours_metrics["coverage"],
        "mapie_coverage": mapie_metrics["coverage"],
        "coverage_abs_diff": abs(ours_metrics["coverage"] - mapie_metrics["coverage"]),
        "ours_mean_set_size": ours_metrics["mean_set_size"],
        "mapie_mean_set_size": mapie_metrics["mean_set_size"],
        "mean_set_size_abs_diff": abs(
            ours_metrics["mean_set_size"] - mapie_metrics["mean_set_size"]
        ),
        "exact_set_agreement": exact_match,
    }
