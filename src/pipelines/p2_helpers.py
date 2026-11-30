"""Pure helpers for the Phase P2 pitfall audit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.core.constants import TARGET_COL
from src.core.logging import get_logger
from src.core.types import to_positive_probs
from src.data.splitter import compute_feature_hashes
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.significance import (
    bootstrap_confidence_interval,
    cluster_bootstrap_ci,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

logger = get_logger(__name__)

__all__ = [
    "ARMS",
    "PitfallArm",
    "eval_matrix_folds",
    "eval_pipeline_folds",
    "naive_oversample",
    "row_level_folds",
    "smote_like",
    "summarize_pitfalls",
]

SplitMode = Literal["grouped", "row_level"]


@dataclass(frozen=True)
class PitfallArm:
    """One audit arm that isolates a single leakage or preprocessing mechanism."""

    name: str
    mechanism: str
    split_mode: SplitMode


ARMS: tuple[PitfallArm, ...] = (
    PitfallArm(
        "clean_reference",
        "Grouped feature-hash CV on deduplicated CLEAN dev cohort",
        "grouped",
    ),
    PitfallArm(
        "split_after_scaling",
        "Scaler fitted on all rows before CV split",
        "row_level",
    ),
    PitfallArm(
        "feature_select_before_split",
        "Top-k features selected by AUC on the full dev cohort",
        "row_level",
    ),
    PitfallArm(
        "oversample_before_split",
        "Random minority oversampling before CV split",
        "row_level",
    ),
    PitfallArm(
        "smote_before_split",
        "SMOTE synthetic oversampling before CV split",
        "row_level",
    ),
    PitfallArm(
        "no_dedup_leakage",
        "Exact/feature duplicates appear in both train and validation",
        "row_level",
    ),
    PitfallArm(
        "tune_on_test",
        "Model capacity chosen directly on the evaluation fold",
        "row_level",
    ),
    PitfallArm(
        "calibrate_on_test",
        "Platt calibrator fitted on the evaluation fold itself",
        "row_level",
    ),
    PitfallArm(
        "impute_impossible_before_split",
        "Impossible BP values imputed with medians computed on all rows",
        "row_level",
    ),
)


def overlap_stats(
    train_hashes: np.ndarray,
    val_hashes: np.ndarray,
) -> int:
    """Count feature-hash groups shared between train and validation rows."""
    return len(set(train_hashes.tolist()) & set(val_hashes.tolist()))


def eval_pipeline_folds(
    df: pd.DataFrame,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    pipeline_factory: Callable[[], Any],
    seed: int,
    arm: PitfallArm,
) -> list[dict[str, Any]]:
    """Fit a full pipeline per fold and return per-fold metrics."""
    y_all = df[TARGET_COL].to_numpy(dtype=np.int64)
    hashes = compute_feature_hashes(df).to_numpy(dtype=np.uint64)
    rows: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        pipeline = pipeline_factory()
        pipeline.fit(df.iloc[tr_idx], y_all[tr_idx])
        probs = to_positive_probs(pipeline.predict_proba(df.iloc[va_idx]))
        metrics = compute_classification_metrics(y_all[va_idx], probs)
        rows.append(
            {
                "pitfall": arm.name,
                "mechanism": arm.mechanism,
                "split_mode": arm.split_mode,
                "seed": seed,
                "fold": fold_idx,
                "n_train": len(tr_idx),
                "n_val": len(va_idx),
                "overlap_groups": overlap_stats(hashes[tr_idx], hashes[va_idx]),
                **metrics,
            }
        )
    return rows


def eval_matrix_folds(
    X: np.ndarray,
    y: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    estimator_factory: Callable[[], Any],
    seed: int,
    arm: PitfallArm,
    overlap_source: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Fit an un-wrapped estimator on precomputed matrices per fold."""
    hashes = (
        compute_feature_hashes(overlap_source).to_numpy(dtype=np.uint64)
        if overlap_source is not None
        else np.arange(len(y), dtype=np.uint64)
    )
    rows: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        estimator = estimator_factory()
        estimator.fit(X[tr_idx], y[tr_idx])
        probs = to_positive_probs(estimator.predict_proba(X[va_idx]))
        metrics = compute_classification_metrics(y[va_idx], probs)
        rows.append(
            {
                "pitfall": arm.name,
                "mechanism": arm.mechanism,
                "split_mode": arm.split_mode,
                "seed": seed,
                "fold": fold_idx,
                "n_train": len(tr_idx),
                "n_val": len(va_idx),
                "overlap_groups": overlap_stats(hashes[tr_idx], hashes[va_idx]),
                **metrics,
            }
        )
    return rows


def row_level_folds(
    y: np.ndarray, *, n_folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deliberately leaky row-level stratified folds."""
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y))


def naive_oversample(
    X: np.ndarray, y: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Random minority oversampling before splitting."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(y)
    minority = int(np.argmin(counts))
    n_majority = int(counts.max())
    minority_idx = np.flatnonzero(y == minority)
    extra = rng.choice(minority_idx, size=n_majority - len(minority_idx), replace=True)
    indices = np.concatenate([np.arange(len(y)), extra])
    return X[indices], y[indices]


def smote_like(
    X: np.ndarray, y: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Use real SMOTE when imbalanced-learn is installed, else random oversampling."""
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        logger.warning("imbalanced-learn not installed; using random oversampling.")
        return naive_oversample(X, y, seed)
    sampler = SMOTE(random_state=seed)
    X_res, y_res = sampler.fit_resample(X, y)
    return np.asarray(X_res, dtype=np.float64), np.asarray(y_res, dtype=np.int64)


def smote_is_available() -> bool:
    """Return whether the optional imbalanced-learn SMOTE implementation imports."""
    try:
        from imblearn.over_sampling import SMOTE  # noqa: F401
    except ImportError:
        return False
    return True


def summarize_pitfalls(
    per_fold_df: pd.DataFrame, *, n_bootstrap: int, seed: int = 42
) -> pd.DataFrame:
    """Aggregate seed-clustered metrics and estimate deltas against clean protocol."""
    reference = (
        per_fold_df[per_fold_df["pitfall"] == "clean_reference"]
        .groupby("seed")["auc"]
        .mean()
    )
    records: list[dict[str, Any]] = []
    for name, group in per_fold_df.groupby("pitfall", sort=False):
        metrics: dict[str, float] = {}
        for col in ("auc", "accuracy", "brier", "ece"):
            values = group[col].dropna().to_numpy(dtype=np.float64)
            metrics[f"{col}_mean"] = float(values.mean())
            metrics[f"{col}_std"] = (
                float(values.std(ddof=1)) if values.size > 1 else 0.0
            )
            low, high = cluster_bootstrap_ci(
                group,
                value_col=col,
                cluster_col="seed",
                n_resamples=n_bootstrap,
                seed=seed,
            )
            metrics[f"{col}_ci_low"] = low
            metrics[f"{col}_ci_high"] = high

        pitfall_by_seed = group.groupby("seed")["auc"].mean()
        common_seeds = pitfall_by_seed.index.intersection(reference.index)
        deltas = (
            pitfall_by_seed.loc[common_seeds] - reference.loc[common_seeds]
        ).dropna()
        values = deltas.to_numpy(dtype=np.float64)
        delta_mean = float(values.mean()) if values.size else 0.0
        delta_std = float(values.std(ddof=1)) if values.size > 1 else 0.0
        delta_low, delta_high = bootstrap_confidence_interval(
            values, n_resamples=n_bootstrap, seed=seed
        )
        if name == "clean_reference" or values.size == 0:
            verdict = "reference"
        elif delta_low > 0.0:
            verdict = "inflated"
        elif delta_high < 0.0:
            verdict = "deflated"
        else:
            verdict = "no_effect"
        records.append(
            {
                "pitfall": name,
                "mechanism": group["mechanism"].iloc[0],
                **metrics,
                "delta_auc_vs_clean": delta_mean,
                "delta_auc_std": delta_std,
                "delta_auc_ci_low": delta_low,
                "delta_auc_ci_high": delta_high,
                "overlap_groups_max": int(group["overlap_groups"].max()),
                "n_seeds": int(group["seed"].nunique()),
                "n_folds": int(group["fold"].nunique()),
                "verdict": verdict,
            }
        )
    return pd.DataFrame(records)
