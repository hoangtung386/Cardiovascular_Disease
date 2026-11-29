"""Selective prediction (abstain) and risk-coverage analysis (C2-c)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from src.core.types import ensure_binary_labels, to_positive_probs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

ConfidenceMethod = Literal["max_prob", "margin"]


def compute_confidence_scores(
    y_prob: ArrayLike,
    *,
    method: ConfidenceMethod = "max_prob",
) -> NDArray[np.float64]:
    """Compute per-sample scalar confidence in ``[0.5, 1.0]`` or ``[0.0, 1.0]``."""
    p = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    if method == "max_prob":
        return np.maximum(p, 1.0 - p)
    if method == "margin":
        return np.abs(2.0 * p - 1.0)
    raise ValueError(f"Unsupported confidence method: {method!r}")


def compute_risk_coverage_curve(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    coverages: Sequence[float] | None = None,
    confidence_method: ConfidenceMethod = "max_prob",
) -> pd.DataFrame:
    """Evaluate selective risk (1 - accuracy on accepted samples) vs. coverage."""
    labels = ensure_binary_labels(y_true)
    probs = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    preds = (probs >= 0.5).astype(np.int64)
    errors = (preds != labels).astype(np.float64)
    confidence = compute_confidence_scores(probs, method=confidence_method)

    order = np.argsort(-confidence, kind="stable")
    sorted_conf = confidence[order]
    sorted_err = errors[order]
    n_total = labels.size

    if coverages is None:
        cov_grid = np.linspace(0.1, 1.0, 19)
    else:
        cov_grid = np.asarray(list(coverages), dtype=np.float64)

    rows: list[dict[str, float]] = []
    for target_cov in cov_grid:
        k = max(1, min(n_total, round(float(target_cov) * n_total)))
        risk = float(sorted_err[:k].mean())
        rows.append(
            {
                "coverage": k / n_total,
                "n_accepted": float(k),
                "threshold": float(sorted_conf[k - 1]),
                "risk": risk,
                "accuracy": 1.0 - risk,
            }
        )
    return pd.DataFrame(rows)


def compute_aurc(risk_coverage_df: pd.DataFrame) -> float:
    """Compute Area Under the Risk-Coverage Curve (lower is better)."""
    if len(risk_coverage_df) < 2:
        return float(risk_coverage_df["risk"].mean()) if len(risk_coverage_df) else 0.0
    ordered = risk_coverage_df.sort_values("coverage")
    return float(
        np.trapezoid(
            ordered["risk"].to_numpy(dtype=np.float64),
            ordered["coverage"].to_numpy(dtype=np.float64),
        )
    )


def evaluate_selective_targets(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    risk_targets: Sequence[float] = (0.05, 0.10, 0.15),
    confidence_method: ConfidenceMethod = "max_prob",
) -> list[dict[str, float]]:
    """Report highest achievable coverage whose selective risk <= target risk."""
    curve = compute_risk_coverage_curve(
        y_true,
        y_prob,
        coverages=np.linspace(0.05, 1.0, 96).tolist(),
        confidence_method=confidence_method,
    )
    results: list[dict[str, float]] = []
    for target in risk_targets:
        feasible = curve[curve["risk"] <= float(target)]
        if feasible.empty:
            results.append(
                {
                    "target_risk": float(target),
                    "achievable_coverage": 0.0,
                    "achieved_risk": float("nan"),
                    "confidence_threshold": float("nan"),
                }
            )
        else:
            best = feasible.sort_values("coverage", ascending=False).iloc[0]
            results.append(
                {
                    "target_risk": float(target),
                    "achievable_coverage": float(best["coverage"]),
                    "achieved_risk": float(best["risk"]),
                    "confidence_threshold": float(best["threshold"]),
                }
            )
    return results
