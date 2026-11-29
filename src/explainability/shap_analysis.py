"""SHAP global importance, grouped attribution, and cross-seed stability."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import stats

from src.core.constants import FEATURE_GROUPS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray
    from sklearn.pipeline import Pipeline

__all__ = [
    "ShapArtifacts",
    "clinical_direction_sanity_check",
    "compute_rank_stability",
    "compute_shap_artifacts",
    "compute_shap_summary",
    "grouped_importance",
    "jaccard_top_k",
]


@dataclass(frozen=True)
class ShapArtifacts:
    """SHAP values plus the transformed matrix needed for beeswarm/waterfall plots."""

    summary: pd.DataFrame
    shap_matrix: NDArray[np.float64]
    x_transformed: NDArray[np.float64]
    feature_names: tuple[str, ...]
    base_value: float
    row_indices: NDArray[np.int64]


def _extract_positive_shap(raw_values: Any) -> NDArray[np.float64]:
    """Normalize SHAP output across TreeExplainer/LinearExplainer versions."""
    if isinstance(raw_values, list):
        return np.asarray(raw_values[-1], dtype=np.float64)
    arr = np.asarray(raw_values, dtype=np.float64)
    if arr.ndim == 3:
        return arr[:, :, -1]
    return arr


def _expected_value(explainer: Any) -> float:
    raw = getattr(explainer, "expected_value", 0.0)
    if isinstance(raw, (list, tuple, np.ndarray)):
        arr = np.asarray(raw, dtype=np.float64).ravel()
        return float(arr[-1]) if arr.size else 0.0
    return float(raw)


def compute_shap_artifacts(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    *,
    max_samples: int = 1000,
    seed: int = 42,
) -> ShapArtifacts:
    """Compute SHAP values, global importance, and plot-ready artifacts."""
    import shap

    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]

    if len(X_eval) > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(X_eval), size=max_samples, replace=False))
        X_sample = X_eval.iloc[idx]
    else:
        idx = np.arange(len(X_eval))
        X_sample = X_eval

    X_trans = np.asarray(prep.transform(X_sample), dtype=np.float64)
    feature_names = list(prep.get_feature_names_out())

    clf_cls_name = type(clf).__name__.lower()
    if any(
        token in clf_cls_name
        for token in ("lgbm", "xgb", "catboost", "forest", "trees", "tree")
    ):
        explainer: Any = shap.TreeExplainer(clf)
        raw_shap = explainer.shap_values(X_trans)
    elif "logistic" in clf_cls_name:
        explainer = shap.LinearExplainer(clf, X_trans)
        raw_shap = explainer.shap_values(X_trans)
    else:
        explainer = shap.Explainer(clf.predict_proba, X_trans[: min(100, len(X_trans))])
        raw_shap = explainer(X_trans).values  # noqa: PD011

    shap_matrix = _extract_positive_shap(raw_shap)
    rows: list[dict[str, Any]] = []
    for j, fname in enumerate(feature_names):
        col_vals = X_trans[:, j]
        s_vals = shap_matrix[:, j]
        if np.std(col_vals) > 0.0 and np.std(s_vals) > 0.0:
            correlation, _ = stats.spearmanr(col_vals, s_vals)
            direction_corr = float(correlation)
        else:
            direction_corr = 0.0

        rows.append(
            {
                "feature": fname,
                "mean_abs_shap": float(np.mean(np.abs(s_vals))),
                "mean_signed_shap": float(np.mean(s_vals)),
                "direction_spearman_r": direction_corr,
            }
        )

    summary_df = (
        pd.DataFrame(rows)
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    summary_df["rank"] = np.arange(1, len(summary_df) + 1)
    return ShapArtifacts(
        summary=summary_df,
        shap_matrix=shap_matrix,
        x_transformed=X_trans,
        feature_names=tuple(feature_names),
        base_value=_expected_value(explainer),
        row_indices=np.asarray(idx, dtype=np.int64),
    )


def compute_shap_summary(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    *,
    max_samples: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, NDArray[np.float64]]:
    """Backward-compatible wrapper returning ``(summary, shap_matrix)``."""
    artifacts = compute_shap_artifacts(
        pipeline, X_eval, max_samples=max_samples, seed=seed
    )
    return artifacts.summary, artifacts.shap_matrix


def grouped_importance(
    summary_df: pd.DataFrame,
    *,
    feature_groups: dict[str, tuple[str, ...]] = FEATURE_GROUPS,
) -> pd.DataFrame:
    """Aggregate mean(|SHAP|) into clinically interpretable feature families."""
    lookup = summary_df.set_index("feature")["mean_abs_shap"]
    rows: list[dict[str, Any]] = []
    for group, members in feature_groups.items():
        present = [name for name in members if name in lookup.index]
        rows.append(
            {
                "feature_group": group,
                "n_features": len(present),
                "mean_abs_shap_sum": float(lookup.loc[present].sum())
                if present
                else 0.0,
                "features": ",".join(present),
            }
        )
    result = pd.DataFrame(rows).sort_values("mean_abs_shap_sum", ascending=False)
    total = float(result["mean_abs_shap_sum"].sum())
    result["share_of_total"] = result["mean_abs_shap_sum"] / total if total > 0 else 0.0
    return result.reset_index(drop=True)


def jaccard_top_k(rankings: Sequence[Sequence[str]], k: int = 10) -> float:
    """Mean pairwise Jaccard overlap of top-k feature sets across rankings."""
    sets = [set(list(ranking)[:k]) for ranking in rankings]
    if len(sets) < 2:
        return 1.0
    scores = [
        len(sets[i] & sets[j]) / len(sets[i] | sets[j])
        for i, j in combinations(range(len(sets)), 2)
    ]
    return float(np.mean(scores))


def compute_rank_stability(
    importance_per_seed: dict[int, pd.Series],
    *,
    top_k: int = 10,
) -> dict[str, float]:
    """Compute pairwise Spearman rank correlations and Jaccard top-k stability."""
    seeds = sorted(importance_per_seed)
    rankings = [
        importance_per_seed[seed].sort_values(ascending=False).index.tolist()
        for seed in seeds
    ]
    if len(seeds) < 2:
        return {
            "mean_spearman_r": 1.0,
            "min_spearman_r": 1.0,
            "jaccard_top_k": 1.0,
            "n_pairs": 0,
        }

    correlations: list[float] = []
    for seed_a, seed_b in combinations(seeds, 2):
        aligned = pd.concat(
            [importance_per_seed[seed_a], importance_per_seed[seed_b]],
            axis=1,
            join="inner",
        )
        r_value, _ = stats.spearmanr(aligned.iloc[:, 0], aligned.iloc[:, 1])
        correlations.append(float(r_value))

    return {
        "mean_spearman_r": float(np.mean(correlations)),
        "min_spearman_r": float(np.min(correlations)),
        "jaccard_top_k": jaccard_top_k(rankings, k=top_k),
        "n_pairs": len(correlations),
    }


def clinical_direction_sanity_check(
    summary_df: pd.DataFrame,
    *,
    expected_positive: Sequence[str],
    expected_negative: Sequence[str],
) -> pd.DataFrame:
    """Verify whether SHAP feature-value correlations match clinical expectation."""
    lookup = summary_df.set_index("feature")
    records: list[dict[str, Any]] = []

    for expected_sign, cols in ((1, expected_positive), (-1, expected_negative)):
        for feat in cols:
            if feat not in lookup.index:
                continue
            r_value = float(lookup.loc[feat, "direction_spearman_r"])
            observed_sign = 1 if r_value > 0 else (-1 if r_value < 0 else 0)
            records.append(
                {
                    "feature": feat,
                    "expected_direction": (
                        "positive" if expected_sign > 0 else "negative"
                    ),
                    "direction_spearman_r": r_value,
                    "mean_abs_shap": float(lookup.loc[feat, "mean_abs_shap"]),
                    "matches_clinical_expectation": observed_sign == expected_sign,
                }
            )
    return pd.DataFrame(records)
