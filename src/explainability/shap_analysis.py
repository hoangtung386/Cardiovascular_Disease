"""SHAP global importance, cross-seed rank stability, and clinical sanity checks."""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import stats

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray
    from sklearn.pipeline import Pipeline


def _extract_positive_shap(raw_values: Any) -> NDArray[np.float64]:
    """Normalize SHAP output across TreeExplainer/LinearExplainer versions."""
    if isinstance(raw_values, list):
        return np.asarray(raw_values[-1], dtype=np.float64)
    arr = np.asarray(raw_values, dtype=np.float64)
    if arr.ndim == 3:
        return arr[:, :, -1]
    return arr


def compute_shap_summary(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    *,
    max_samples: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, NDArray[np.float64]]:
    """Compute SHAP values and global importance/direction summary for a pipeline."""
    import shap

    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]

    if len(X_eval) > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(X_eval), size=max_samples, replace=False))
        X_sample = X_eval.iloc[idx]
    else:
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
            corr, _ = stats.spearmanr(col_vals, s_vals)
            direction_corr = float(corr)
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
    return summary_df, shap_matrix


def compute_rank_stability(
    importance_per_seed: dict[int, pd.Series],
) -> dict[str, float]:
    """Compute pairwise Spearman rank correlations of SHAP importances across seeds."""
    seeds = sorted(importance_per_seed)
    if len(seeds) < 2:
        return {"mean_spearman_r": 1.0, "min_spearman_r": 1.0, "n_pairs": 0}

    corrs: list[float] = []
    for s1, s2 in combinations(seeds, 2):
        aligned = pd.concat(
            [importance_per_seed[s1], importance_per_seed[s2]], axis=1, join="inner"
        )
        r_val, _ = stats.spearmanr(aligned.iloc[:, 0], aligned.iloc[:, 1])
        corrs.append(float(r_val))

    return {
        "mean_spearman_r": float(np.mean(corrs)),
        "min_spearman_r": float(np.min(corrs)),
        "n_pairs": len(corrs),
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
            r_val = float(lookup.loc[feat, "direction_spearman_r"])
            observed_sign = 1 if r_val > 0 else (-1 if r_val < 0 else 0)
            records.append(
                {
                    "feature": feat,
                    "expected_direction": (
                        "positive" if expected_sign > 0 else "negative"
                    ),
                    "direction_spearman_r": r_val,
                    "mean_abs_shap": float(lookup.loc[feat, "mean_abs_shap"]),
                    "matches_clinical_expectation": observed_sign == expected_sign,
                }
            )
    return pd.DataFrame(records)
