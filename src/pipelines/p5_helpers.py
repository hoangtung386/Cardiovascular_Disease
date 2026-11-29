"""Pure helpers for Phase P5 C3 ablations and noise injection."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    compute_classification_metrics,
    summarize_repeated_cv_metrics,
)
from src.evaluation.significance import (
    nadeau_bengio_corrected_ttest,
    tost_equivalence,
    wilcoxon_signed_rank_test,
)
from src.models.registry import build_model_pipeline, fit_and_predict_timed
from src.noise.confident_learning import (
    compute_oof_probabilities_grouped,
    noise_robust_weights,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.core.config import BenchmarkConfig
    from src.core.types import FeatureSetType

__all__ = [
    "inject_label_noise",
    "known_conflict_report",
    "lgbm_factory",
    "noise_injection_experiment",
    "paired_significance",
]

_EQUIVALENCE_MARGIN = 0.005
_ARM_LABELS: tuple[str, ...] = (
    "base",
    "mono",
    "cl",
    "mono_cl",
    "random_weight",
    "mono_random_weight",
)


def inject_label_noise(
    y: np.ndarray, *, rate: float, seed: int
) -> tuple[np.ndarray, int]:
    """Flip a random fraction of training labels for noise-robustness testing."""
    rng = np.random.default_rng(seed)
    flip = rng.random(y.size) < rate
    out = y.copy()
    out[flip] = 1 - out[flip]
    return out, int(flip.sum())


def lgbm_factory(feature_set: FeatureSetType, seed: int) -> Any:
    return build_model_pipeline("lightgbm", feature_set, seed=seed)


def paired_significance(per_fold_df: pd.DataFrame, *, n_folds: int) -> pd.DataFrame:
    """Paired Nadeau-Bengio, Wilcoxon, and TOST comparisons against base."""
    base_df = per_fold_df[per_fold_df["configuration"] == "base"].sort_values(
        ["seed", "fold"]
    )
    rows: list[dict[str, Any]] = []
    for label in _ARM_LABELS:
        if label == "base":
            continue
        candidate = per_fold_df[per_fold_df["configuration"] == label].sort_values(
            ["seed", "fold"]
        )
        if candidate.empty:
            continue
        for metric in ("auc", "brier", "ece"):
            diffs = candidate[metric].to_numpy() - base_df[metric].to_numpy()
            nb = nadeau_bengio_corrected_ttest(diffs, n_folds=n_folds)
            wx = wilcoxon_signed_rank_test(diffs)
            tost = tost_equivalence(diffs, margin=_EQUIVALENCE_MARGIN, n_folds=n_folds)
            rows.append(
                {
                    "comparison": f"{label}_vs_base",
                    "metric": metric,
                    "mean_diff": nb["mean_difference"],
                    "diff_ci_low": nb["mean_difference_ci_low"],
                    "diff_ci_high": nb["mean_difference_ci_high"],
                    "nb_t_stat": nb["t_stat"],
                    "nb_p_value": nb["p_value"],
                    "wilcoxon_p_value": wx["p_value"],
                    "tost_p_value": tost["p_tost"],
                    "equivalent_within_margin": bool(tost["equivalent"]),
                }
            )
    return pd.DataFrame(rows)


def known_conflict_report(
    flagged: list[np.ndarray], truth: list[np.ndarray]
) -> pd.DataFrame:
    """Descriptive precision/recall of confident-learning flags on known conflicts."""
    if not flagged:
        return pd.DataFrame()
    flags = np.concatenate(flagged)
    conflicts = np.concatenate(truth)
    n_flagged = int(flags.sum())
    n_conflicts = int(conflicts.sum())
    precision = (
        float((flags & conflicts).sum() / n_flagged) if n_flagged else float("nan")
    )
    recall = (
        float((flags & conflicts).sum() / n_conflicts) if n_conflicts else float("nan")
    )
    return pd.DataFrame(
        [
            {
                "n_flagged_rows": n_flagged,
                "n_known_conflict_rows": n_conflicts,
                "precision": precision,
                "recall": recall,
                "note": (
                    "Descriptive only; n_conflicts is tiny and estimated across folds."
                ),
            }
        ]
    )


def noise_injection_experiment(
    dev_df: pd.DataFrame,
    y_all: np.ndarray,
    folds: Sequence[tuple[int, int, np.ndarray, np.ndarray]],
    *,
    feature_set: FeatureSetType,
    tuned_params: dict[str, Any],
    cfg: BenchmarkConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inject 5/10/20% label noise and compare base, CL, and oracle training."""
    rows: list[dict[str, Any]] = []
    for noise_rate in (0.05, 0.10, 0.20):
        for seed, fold_idx, tr_idx, va_idx in folds:
            tr_df = dev_df.iloc[tr_idx].reset_index(drop=True)
            va_df = dev_df.iloc[va_idx]
            y_tr_clean = y_all[tr_idx]
            y_va = y_all[va_idx]
            y_tr_noisy, n_flipped = inject_label_noise(
                y_tr_clean, rate=noise_rate, seed=seed + fold_idx
            )

            cl_probs = compute_oof_probabilities_grouped(
                partial(lgbm_factory, feature_set, seed),
                tr_df,
                n_folds=cfg.c3.label_noise.oof_folds,
                seed=seed,
            )
            cl_weights = noise_robust_weights(
                y_tr_noisy,
                cl_probs,
                action=cfg.c3.label_noise.action,
                downweight=cfg.c3.label_noise.downweight,
            )

            for label, labels, weights in (
                ("base_noisy", y_tr_noisy, None),
                ("cl_noisy", y_tr_noisy, cl_weights),
                ("oracle", y_tr_clean, None),
            ):
                pipe = build_model_pipeline(
                    "lightgbm",
                    feature_set,
                    seed=seed,
                    clf_params=tuned_params,
                )
                probs, _, _ = fit_and_predict_timed(
                    pipe, tr_df, labels, va_df, sample_weight=weights
                )
                rows.append(
                    {
                        "noise_rate": noise_rate,
                        "arm": label,
                        "seed": seed,
                        "fold": fold_idx,
                        "n_flipped": n_flipped,
                        **compute_classification_metrics(y_va, probs),
                    }
                )

    noise_df = pd.DataFrame(rows)
    noise_summary = summarize_repeated_cv_metrics(
        noise_df,
        group_cols=("noise_rate", "arm"),
        metric_cols=("auc", "brier", "ece"),
        seed=cfg.base.project.random_seed,
    )
    return noise_df, noise_summary
