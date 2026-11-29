"""Selective prediction (abstain), risk-coverage curves, and fixed-coverage risk."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.core.types import ensure_binary_labels, to_positive_probs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

    from src.core.types import ConfidenceMethod

__all__ = [
    "compute_aurc",
    "compute_confidence_scores",
    "compute_risk_coverage_curve",
    "evaluate_selective_targets",
    "evaluate_singleton_selective",
    "risk_at_fixed_coverage",
]


def compute_confidence_scores(
    y_prob: ArrayLike,
    *,
    method: ConfidenceMethod = "max_prob",
    set_sizes: ArrayLike | None = None,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Compute per-sample scalar confidence (higher = more certain)."""
    probs = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    if method == "max_prob":
        return np.maximum(probs, 1.0 - probs)
    if method == "margin":
        return np.abs(2.0 * probs - 1.0)
    if method == "entropy":
        clipped = np.clip(probs, 1e-12, 1.0 - 1e-12)
        entropy = -(
            clipped * np.log2(clipped) + (1.0 - clipped) * np.log2(1.0 - clipped)
        )
        return 1.0 - entropy
    if method == "neg_set_size":
        if set_sizes is None:
            raise ValueError("set_sizes is required for method='neg_set_size'.")
        return -np.asarray(set_sizes, dtype=np.float64)
    if method == "random":
        rng = np.random.default_rng(seed)
        return rng.permutation(probs.size).astype(np.float64)
    raise ValueError(f"Unsupported confidence method: {method!r}")


def compute_risk_coverage_curve(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    coverages: Sequence[float] | None = None,
    confidence_method: ConfidenceMethod = "max_prob",
    set_sizes: ArrayLike | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate selective risk (1 - accuracy on accepted samples) vs. coverage."""
    labels = ensure_binary_labels(y_true)
    probs = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    preds = (probs >= 0.5).astype(np.int64)
    errors = (preds != labels).astype(np.float64)
    confidence = compute_confidence_scores(
        probs, method=confidence_method, set_sizes=set_sizes, seed=seed
    )

    order = np.argsort(-confidence, kind="stable")
    sorted_conf = confidence[order]
    sorted_err = errors[order]
    n_total = labels.size

    cov_grid = (
        np.linspace(0.1, 1.0, 19)
        if coverages is None
        else np.asarray(list(coverages), dtype=np.float64)
    )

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
    set_sizes: ArrayLike | None = None,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Report highest achievable coverage whose selective risk <= target risk."""
    curve = compute_risk_coverage_curve(
        y_true,
        y_prob,
        coverages=np.linspace(0.05, 1.0, 96).tolist(),
        confidence_method=confidence_method,
        set_sizes=set_sizes,
        seed=seed,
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


def risk_at_fixed_coverage(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    coverages: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    confidence_method: ConfidenceMethod = "max_prob",
    set_sizes: ArrayLike | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Selective risk at pre-specified coverage levels (not the reverse)."""
    labels = ensure_binary_labels(y_true)
    probs = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    preds = (probs >= 0.5).astype(np.int64)
    errors = (preds != labels).astype(np.float64)
    confidence = compute_confidence_scores(
        probs, method=confidence_method, set_sizes=set_sizes, seed=seed
    )
    order = np.argsort(-confidence, kind="stable")
    sorted_conf = confidence[order]
    sorted_err = errors[order]
    n_total = labels.size

    rows: list[dict[str, float | str]] = []
    for coverage in coverages:
        k = max(1, min(n_total, round(float(coverage) * n_total)))
        risk = float(sorted_err[:k].mean())
        rows.append(
            {
                "coverage": k / n_total,
                "n_accepted": float(k),
                "risk": risk,
                "accuracy": 1.0 - risk,
                "threshold": float(sorted_conf[k - 1]),
                "method": confidence_method,
            }
        )
    return pd.DataFrame(rows)


def evaluate_singleton_selective(
    y_true: ArrayLike,
    prediction_sets: Sequence[set[int]],
) -> dict[str, float]:
    """Risk and coverage restricted to singleton conformal prediction sets."""
    labels = ensure_binary_labels(y_true)
    shapes = np.array([len(item) for item in prediction_sets], dtype=np.int64)
    singleton_mask = shapes == 1
    n_singletons = int(singleton_mask.sum())
    if n_singletons == 0:
        return {
            "singleton_rate": 0.0,
            "risk_on_singletons": float("nan"),
            "coverage_on_singletons": float("nan"),
        }

    singleton_labels = labels[singleton_mask]
    singleton_indices = np.flatnonzero(singleton_mask)
    singleton_preds = np.array(
        [next(iter(prediction_sets[int(i)])) for i in singleton_indices],
        dtype=np.int64,
    )
    covered = float(
        np.mean(
            [int(labels[int(i)]) in prediction_sets[int(i)] for i in singleton_indices]
        )
    )
    return {
        "singleton_rate": n_singletons / labels.size,
        "risk_on_singletons": float(np.mean(singleton_preds != singleton_labels)),
        "coverage_on_singletons": covered,
    }
