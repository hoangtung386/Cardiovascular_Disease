"""Phase P1 pipeline: Leakage-free baseline benchmark across RAW/CLEAN & features."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.core.config import load_benchmark_config
from src.core.constants import TARGET_COL
from src.core.io import save_dataframe_csv, save_json_with_provenance
from src.core.logging import get_logger
from src.core.seeding import set_global_seed
from src.data.splitter import generate_repeated_cv_splits
from src.evaluation.metrics import (
    compute_classification_metrics,
    summarize_repeated_cv_metrics,
)
from src.models.registry import build_model_pipeline, fit_and_predict_timed
from src.models.tuning import tune_model
from src.pipelines.common import load_dev_cohort
from src.reporting.plots import plot_p1_model_comparison

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.core.config import BenchmarkConfig
    from src.core.types import FeatureSetType, VariantName

logger = get_logger(__name__)

_METRIC_COLS: tuple[str, ...] = (
    "auc",
    "accuracy",
    "f1",
    "sensitivity",
    "specificity",
    "brier",
    "log_loss",
    "ece",
    "train_time_s",
    "infer_time_s",
)


def run_p1_baselines(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
    variants: Sequence[VariantName] | None = None,
    feature_sets: Sequence[FeatureSetType] | None = None,
    seeds: Sequence[int] | None = None,
    models: Sequence[str] | None = None,
    tune: bool = False,
) -> dict[str, Any]:
    """Run repeated stratified grouped 5-fold CV for all enabled P1 baselines."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    set_global_seed(cfg.base.project.random_seed)

    active_variants = tuple(variants) if variants is not None else cfg.models.variants
    active_features = (
        tuple(feature_sets) if feature_sets is not None else cfg.models.feature_sets
    )
    active_seeds = tuple(seeds) if seeds is not None else cfg.base.splits.seeds
    active_models = (
        list(models) if models is not None else cfg.models.enabled_model_names()
    )

    records: list[dict[str, Any]] = []
    tuned_params_log: dict[str, dict[str, Any]] = {}

    for variant in active_variants:
        dev_df = load_dev_cohort(cfg, variant, data_path=data_path)
        y_all = dev_df[TARGET_COL].to_numpy(dtype=np.int64)
        folds = generate_repeated_cv_splits(
            dev_df, n_folds=cfg.base.splits.n_folds, seeds=active_seeds
        )

        for feature_set in active_features:
            for model_name in active_models:
                spec = cfg.models.models[model_name]
                clf_params: dict[str, Any] | None = None
                if tune:
                    first_train_idx = folds[0][2]
                    tune_res = tune_model(
                        model_name,
                        dev_df.iloc[first_train_idx].reset_index(drop=True),
                        feature_set=feature_set,
                        tuning_config=cfg.models.tuning,
                    )
                    clf_params = dict(tune_res["best_params"])
                    tuned_params_log[f"{variant}__{feature_set}__{model_name}"] = (
                        tune_res
                    )

                logger.info(
                    "P1 running variant=%s feature_set=%s model=%s (%d folds, tune=%s)",
                    variant,
                    feature_set,
                    model_name,
                    len(folds),
                    tune,
                )
                for seed, fold_idx, tr_idx, va_idx in folds:
                    pipe = build_model_pipeline(
                        model_name,
                        feature_set,
                        seed=seed,
                        model_family=spec.family,
                        clf_params=clf_params,
                    )
                    y_prob, train_t, infer_t = fit_and_predict_timed(
                        pipe, dev_df.iloc[tr_idx], y_all[tr_idx], dev_df.iloc[va_idx]
                    )
                    metrics = compute_classification_metrics(
                        y_all[va_idx],
                        y_prob,
                        n_bins=cfg.calibration.ece_n_bins,
                        ece_strategy=cfg.calibration.ece_strategy,
                    )
                    records.append(
                        {
                            "variant": variant,
                            "feature_set": feature_set,
                            "model": model_name,
                            "seed": seed,
                            "fold": fold_idx,
                            "n_train": len(tr_idx),
                            "n_val": len(va_idx),
                            "train_time_s": train_t,
                            "infer_time_s": infer_t,
                            **metrics,
                        }
                    )

    per_fold_df = pd.DataFrame(records)
    summary_df = summarize_repeated_cv_metrics(
        per_fold_df,
        group_cols=("variant", "feature_set", "model"),
        metric_cols=_METRIC_COLS,
        n_bootstrap=cfg.c3.significance.n_bootstrap,
        seed=cfg.base.project.random_seed,
    )

    out_dir = Path(cfg.base.outputs.p1_dir)
    save_dataframe_csv(per_fold_df, out_dir / "p1_per_fold_metrics.csv")
    save_dataframe_csv(summary_df, out_dir / "p1_summary_metrics.csv")
    if tuned_params_log:
        save_json_with_provenance(
            {"tuned_models": tuned_params_log},
            out_dir / "p1_tuned_params.json",
            seed=cfg.base.project.random_seed,
            config=cfg.to_hashable_dict(),
        )

    fig_path = plot_p1_model_comparison(
        summary_df, Path(cfg.base.outputs.figures_dir) / "p1"
    )
    payload = {
        "n_evaluations": len(per_fold_df),
        "tuned": tune,
        "best_by_auc": summary_df.sort_values("auc_mean", ascending=False)
        .head(5)
        .to_dict(orient="records"),
        "figures": [fig_path],
    }
    save_json_with_provenance(
        payload,
        out_dir / "p1_summary.json",
        seed=cfg.base.project.random_seed,
        config=cfg.to_hashable_dict(),
    )
    logger.info("Phase P1 completed. Summary saved to %s", out_dir)
    return payload
