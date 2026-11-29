"""Phase P7 pipeline: SHAP, permutation importance, stability, and clinical checks."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.core.config import load_benchmark_config
from src.core.constants import TARGET_COL
from src.core.io import save_dataframe_csv, save_json_with_provenance
from src.core.logging import get_logger
from src.core.seeding import set_global_seed
from src.data.splitter import generate_grouped_cv_folds
from src.evaluation.significance import bootstrap_confidence_interval
from src.explainability.shap_analysis import (
    ShapArtifacts,
    clinical_direction_sanity_check,
    compute_rank_stability,
    compute_shap_artifacts,
    grouped_importance,
)
from src.models.registry import build_monotonic_gbdt
from src.pipelines.common import load_dev_cohort
from src.reporting.plots import (
    plot_p7_permutation_importance,
    plot_p7_shap_beeswarm,
    plot_p7_shap_dependence,
    plot_p7_shap_importance,
    plot_p7_shap_waterfall,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sklearn.pipeline import Pipeline

    from src.core.config import BenchmarkConfig
    from src.core.types import FeatureSetType

logger = get_logger(__name__)

_DEPENDENCE_FEATURES: tuple[str, ...] = (
    "age_years",
    "ap_hi",
    "cholesterol",
    "bmi",
)


def _permutation_table(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
    *,
    seed: int,
    max_samples: int = 5000,
    n_repeats: int = 10,
) -> pd.DataFrame:
    """Model-agnostic permutation importance on raw clinical features."""
    if len(X_eval) > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(X_eval), size=max_samples, replace=False))
        X_eval = X_eval.iloc[idx].reset_index(drop=True)
        y_eval = y_eval[idx]

    result = permutation_importance(
        pipeline,
        X_eval,
        y_eval,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    table = pd.DataFrame(
        {
            "feature": list(X_eval.columns),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    table["rank"] = np.arange(1, len(table) + 1)
    return table.reset_index(drop=True)


def run_p7_explainability(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
    seeds: Sequence[int] | None = None,
    feature_set: FeatureSetType = "engineered",
    max_samples: int = 1000,
    run_permutation: bool = True,
) -> dict[str, Any]:
    """Compute SHAP importance, grouped attribution, stability, and P7 figures."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    base_seed = cfg.base.project.random_seed
    set_global_seed(base_seed)

    active_seeds = tuple(seeds) if seeds is not None else cfg.base.splits.seeds
    dev_df = load_dev_cohort(cfg, "CLEAN", data_path=data_path)

    importance_per_seed: dict[int, pd.Series] = {}
    seed_summaries: list[pd.DataFrame] = []
    artifacts_by_seed: dict[int, ShapArtifacts] = {}
    reference_pipe: Pipeline | None = None
    reference_eval: pd.DataFrame | None = None
    reference_y: np.ndarray | None = None

    for seed in active_seeds:
        tr_idx, va_idx = generate_grouped_cv_folds(
            dev_df, n_splits=cfg.base.splits.n_folds, seed=seed
        )[0]
        pipe = build_monotonic_gbdt(feature_set, seed=seed)
        y_tr = dev_df.iloc[tr_idx][TARGET_COL].to_numpy(np.int64)
        pipe.fit(dev_df.iloc[tr_idx], y_tr)
        artifacts = compute_shap_artifacts(
            pipe, dev_df.iloc[va_idx], max_samples=max_samples, seed=seed
        )
        artifacts_by_seed[seed] = artifacts
        summary_df = artifacts.summary.copy()
        summary_df["seed"] = seed
        seed_summaries.append(summary_df)
        importance_per_seed[seed] = summary_df.set_index("feature")["mean_abs_shap"]

        if reference_pipe is None:
            reference_pipe = pipe
            reference_eval = dev_df.iloc[va_idx].reset_index(drop=True)
            reference_y = dev_df.iloc[va_idx][TARGET_COL].to_numpy(np.int64)

    combined_df = pd.concat(seed_summaries, ignore_index=True)
    agg_df = (
        combined_df.groupby("feature", as_index=False)[
            ["mean_abs_shap", "mean_signed_shap", "direction_spearman_r"]
        ]
        .mean()
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    agg_df["rank"] = np.arange(1, len(agg_df) + 1)
    ci_bounds = [
        bootstrap_confidence_interval(
            combined_df.loc[
                combined_df["feature"] == feature, "mean_abs_shap"
            ].to_numpy(dtype=np.float64),
            seed=base_seed,
        )
        for feature in agg_df["feature"]
    ]
    agg_df["mean_abs_shap_ci_low"] = [low for low, _ in ci_bounds]
    agg_df["mean_abs_shap_ci_high"] = [high for _, high in ci_bounds]

    stability = compute_rank_stability(importance_per_seed)
    grouped_df = grouped_importance(agg_df)
    sanity_df = clinical_direction_sanity_check(
        agg_df,
        expected_positive=cfg.c3.monotonic_constraints.increasing,
        expected_negative=cfg.c3.monotonic_constraints.decreasing,
    )

    out_dir = Path(cfg.base.outputs.p7_dir)
    fig_dir = Path(cfg.base.outputs.figures_dir) / "p7"
    figures: list[str] = [plot_p7_shap_importance(agg_df, fig_dir)]
    save_dataframe_csv(agg_df, out_dir / "p7_shap_global_importance.csv")
    save_dataframe_csv(grouped_df, out_dir / "p7_grouped_importance.csv")
    save_dataframe_csv(sanity_df, out_dir / "p7_clinical_direction_check.csv")

    primary = artifacts_by_seed[active_seeds[0]]
    figures.append(plot_p7_shap_beeswarm(primary, fig_dir))
    figures.extend(plot_p7_shap_dependence(primary, _DEPENDENCE_FEATURES, fig_dir))

    if reference_pipe is not None and reference_eval is not None:
        probs = reference_pipe.predict_proba(reference_eval.iloc[primary.row_indices])[
            :, 1
        ]
        n_cases = len(probs)
        case_positions = [
            round(quantile * (n_cases - 1)) for quantile in (0.10, 0.50, 0.90)
        ]
        figures.extend(
            plot_p7_shap_waterfall(
                primary,
                case_positions,
                fig_dir,
                labels=("low_risk", "median_risk", "high_risk"),
            )
        )

    permutation_df = pd.DataFrame()
    if (
        run_permutation
        and reference_pipe is not None
        and reference_eval is not None
        and reference_y is not None
    ):
        permutation_df = _permutation_table(
            reference_pipe,
            reference_eval.drop(columns=[TARGET_COL]),
            reference_y,
            seed=base_seed,
        )
        save_dataframe_csv(permutation_df, out_dir / "p7_permutation_importance.csv")
        figures.append(plot_p7_permutation_importance(permutation_df, fig_dir))

    payload = {
        "rank_stability": stability,
        "grouped_importance": grouped_df.to_dict(orient="records"),
        "clinical_direction_all_matched": bool(
            sanity_df["matches_clinical_expectation"].all()
        )
        if not sanity_df.empty
        else False,
        "top_features": agg_df.head(15).to_dict(orient="records"),
        "permutation_top_features": permutation_df.head(10).to_dict(orient="records"),
        "figures": figures,
    }
    save_json_with_provenance(
        payload,
        out_dir / "p7_summary.json",
        seed=base_seed,
        config=cfg.to_hashable_dict(),
    )
    logger.info("Phase P7 SHAP explainability completed. Saved to %s", out_dir)
    return payload
