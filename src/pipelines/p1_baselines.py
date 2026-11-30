"""Phase P1 pipeline: leakage-free baseline benchmark across variants & features."""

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
from src.data.splitter import (
    generate_repeated_cv_splits,
    split_tuning_eval_grouped,
)
from src.evaluation.metrics import (
    compute_classification_metrics,
    summarize_repeated_cv_metrics,
)
from src.models.registry import (
    build_ensemble_pipeline,
    build_model_pipeline,
    fit_and_predict_timed,
    tune_model,
)
from src.pipelines.common import load_dev_cohort
from src.reporting.plots import plot_p1_model_comparison

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sklearn.base import BaseEstimator

    from src.core.config import BenchmarkConfig
    from src.core.types import FeatureSetType, ScalerType, VariantName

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
    "mce",
    "calibration_slope",
    "calibration_intercept",
    "train_time_s",
    "infer_time_s",
)


def _make_pipeline(
    model_name: str,
    cfg: BenchmarkConfig,
    feature_set: FeatureSetType,
    *,
    seed: int,
    scaler: ScalerType,
    params_by_model: dict[str, dict[str, Any]] | None = None,
) -> BaseEstimator:
    """Build a single model or soft-voting ensemble pipeline."""
    if model_name in cfg.models.ensembles:
        ensemble = cfg.models.ensembles[model_name]
        return build_ensemble_pipeline(
            ensemble.members,
            feature_set,
            seed=seed,
            params_by_model=params_by_model,
            weights=ensemble.weights,
            scaler=scaler,
        )
    spec = cfg.models.models[model_name]
    clf_params = (params_by_model or {}).get(model_name)
    return build_model_pipeline(
        model_name,
        feature_set,
        seed=seed,
        model_family=spec.family,
        clf_params=clf_params,
        scaler=scaler,
    )


def _tune_single_models(
    cfg: BenchmarkConfig,
    tune_df: pd.DataFrame,
    *,
    variant: VariantName,
    feature_set: FeatureSetType,
    singles: Sequence[str],
    scaler: ScalerType,
) -> dict[str, dict[str, Any]]:
    """Tune every single model once on the dedicated tuning split."""
    tuned: dict[str, dict[str, Any]] = {}
    for model_name in singles:
        logger.info(
            "P1 tuning variant=%s feature_set=%s model=%s on %d rows",
            variant,
            feature_set,
            model_name,
            len(tune_df),
        )
        tuned[model_name] = tune_model(
            model_name,
            tune_df,
            feature_set=feature_set,
            tuning_config=cfg.models.tuning,
            scaler=scaler,
        )
    return tuned


def _tune_key(
    variant: VariantName,
    feature_set: FeatureSetType,
    model_name: str,
    scaler: ScalerType,
    primary_scaler: ScalerType,
) -> str:
    """Stable key for tuned params; primary scaler keeps the legacy key shape."""
    base = f"{variant}__{feature_set}__{model_name}"
    return base if scaler == primary_scaler else f"{base}::{scaler}"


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
    scaler: ScalerType | None = None,
    scaler_sensitivity: bool = False,
    nested_sensitivity: bool = False,
) -> dict[str, Any]:
    """Run repeated stratified grouped 5-fold CV for all enabled P1 baselines."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    base_seed = cfg.base.project.random_seed
    set_global_seed(base_seed)

    active_variants = tuple(variants) if variants is not None else cfg.models.variants
    active_features = (
        tuple(feature_sets) if feature_sets is not None else cfg.models.feature_sets
    )
    active_seeds = tuple(seeds) if seeds is not None else cfg.base.splits.seeds
    active_names = (
        list(models) if models is not None else cfg.models.all_enabled_estimator_names()
    )
    active_singles = [name for name in active_names if name in cfg.models.models]
    active_scaler: ScalerType = scaler or cfg.models.preprocessing.scaler
    active_scalers: tuple[ScalerType, ...] = (
        cfg.models.preprocessing.scaler_sensitivity
        if scaler_sensitivity
        else (active_scaler,)
    )

    records: list[dict[str, Any]] = []
    tuned_params_log: dict[str, dict[str, Any]] = {}
    tuning_rows: dict[str, int] = {}
    eval_rows: dict[str, int] = {}

    for variant in active_variants:
        dev_df = load_dev_cohort(cfg, variant, data_path=data_path)
        tuning_split = split_tuning_eval_grouped(
            dev_df,
            tune_fraction=cfg.models.tuning.tune_fraction,
            seed=base_seed,
        )
        eval_df = dev_df.iloc[tuning_split.eval_idx].reset_index(drop=True)
        tune_df = dev_df.iloc[tuning_split.tune_idx].reset_index(drop=True)
        y_eval = eval_df[TARGET_COL].to_numpy(dtype=np.int64)
        folds = generate_repeated_cv_splits(
            eval_df, n_folds=cfg.base.splits.n_folds, seeds=active_seeds
        )
        tuning_rows[variant] = len(tune_df)
        eval_rows[variant] = len(eval_df)

        for feature_set in active_features:
            tuned_by_scaler: dict[ScalerType, dict[str, dict[str, Any]]] = {}
            if tune:
                for current_scaler in active_scalers:
                    tuned_by_scaler[current_scaler] = _tune_single_models(
                        cfg,
                        tune_df,
                        variant=variant,
                        feature_set=feature_set,
                        singles=active_singles,
                        scaler=current_scaler,
                    )
                    for model_name, result in tuned_by_scaler[current_scaler].items():
                        tuned_params_log[
                            _tune_key(
                                variant,
                                feature_set,
                                model_name,
                                current_scaler,
                                active_scaler,
                            )
                        ] = result

            for current_scaler in active_scalers:
                params_by_model = {
                    name: result["best_params"]
                    for name, result in tuned_by_scaler.get(current_scaler, {}).items()
                }
                for model_name in active_names:
                    logger.info(
                        "P1 variant=%s features=%s scaler=%s model=%s "
                        "(%d folds, tune=%s)",
                        variant,
                        feature_set,
                        current_scaler,
                        model_name,
                        len(folds),
                        tune,
                    )
                    for seed, fold_idx, tr_idx, va_idx in folds:
                        pipeline = _make_pipeline(
                            model_name,
                            cfg,
                            feature_set,
                            seed=seed,
                            scaler=current_scaler,
                            params_by_model=params_by_model,
                        )
                        y_prob, train_time, infer_time = fit_and_predict_timed(
                            pipeline,
                            eval_df.iloc[tr_idx],
                            y_eval[tr_idx],
                            eval_df.iloc[va_idx],
                        )
                        metrics = compute_classification_metrics(
                            y_eval[va_idx],
                            y_prob,
                            n_bins=cfg.calibration.ece_n_bins,
                            ece_strategy=cfg.calibration.ece_strategy,
                        )
                        records.append(
                            {
                                "variant": variant,
                                "feature_set": feature_set,
                                "scaler": current_scaler,
                                "model": model_name,
                                "seed": seed,
                                "fold": fold_idx,
                                "n_train": len(tr_idx),
                                "n_val": len(va_idx),
                                "train_time_s": train_time,
                                "infer_time_s": infer_time,
                                **metrics,
                            }
                        )

    per_fold_df = pd.DataFrame(records)
    summary_df = summarize_repeated_cv_metrics(
        per_fold_df,
        group_cols=("variant", "feature_set", "scaler", "model"),
        metric_cols=_METRIC_COLS,
        n_bootstrap=cfg.c3.significance.n_bootstrap,
        seed=base_seed,
    )

    out_dir = Path(cfg.base.outputs.p1_dir)
    save_dataframe_csv(per_fold_df, out_dir / "p1_per_fold_metrics.csv")
    save_dataframe_csv(summary_df, out_dir / "p1_summary_metrics.csv")
    if tuned_params_log:
        save_json_with_provenance(
            {"tuned_models": tuned_params_log},
            out_dir / "p1_tuned_params.json",
            seed=base_seed,
            config=cfg.to_hashable_dict(),
        )

    if nested_sensitivity and tune:
        nested_df = _run_nested_sensitivity(
            cfg,
            load_dev_cohort(cfg, active_variants[0], data_path=data_path),
            feature_sets=active_features,
            seeds=active_seeds[:1],
            models=cfg.models.tuning.nested_sensitivity_models,
        )
        save_dataframe_csv(nested_df, out_dir / "p1_nested_sensitivity.csv")

    fig_path = plot_p1_model_comparison(
        summary_df, Path(cfg.base.outputs.figures_dir) / "p1"
    )
    payload = {
        "n_evaluations": len(per_fold_df),
        "tuned": tune,
        "scalers": list(active_scalers),
        "variants": list(active_variants),
        "feature_sets": list(active_features),
        "models": active_names,
        "seeds": list(active_seeds),
        "n_folds": cfg.base.splits.n_folds,
        "tune_fraction": cfg.models.tuning.tune_fraction,
        "n_tuning_rows": tuning_rows,
        "n_eval_rows": eval_rows,
        "best_by_auc": summary_df.sort_values("auc_mean", ascending=False)
        .head(5)
        .to_dict(orient="records"),
        "figures": [fig_path],
    }
    save_json_with_provenance(
        payload,
        out_dir / "p1_summary.json",
        seed=base_seed,
        config=cfg.to_hashable_dict(),
    )
    logger.info("Phase P1 completed. Summary saved to %s", out_dir)
    return payload


def _run_nested_sensitivity(
    cfg: BenchmarkConfig,
    dev_df: pd.DataFrame,
    *,
    feature_sets: Sequence[FeatureSetType],
    seeds: Sequence[int],
    models: Sequence[str],
) -> pd.DataFrame:
    """Tune inside each outer-train fold for the strongest models (sensitivity only)."""
    y_all = dev_df[TARGET_COL].to_numpy(dtype=np.int64)
    folds = generate_repeated_cv_splits(
        dev_df, n_folds=cfg.base.splits.n_folds, seeds=tuple(seeds)
    )
    rows: list[dict[str, Any]] = []
    for feature_set in feature_sets:
        for model_name in models:
            spec = cfg.models.models[model_name]
            for seed, fold_idx, tr_idx, va_idx in folds:
                tune_result = tune_model(
                    model_name,
                    dev_df.iloc[tr_idx].reset_index(drop=True),
                    feature_set=feature_set,
                    tuning_config=cfg.models.tuning,
                    scaler=cfg.models.preprocessing.scaler,
                )
                pipeline = build_model_pipeline(
                    model_name,
                    feature_set,
                    seed=seed,
                    model_family=spec.family,
                    clf_params=tune_result["best_params"],
                    scaler=cfg.models.preprocessing.scaler,
                )
                y_prob, _, _ = fit_and_predict_timed(
                    pipeline, dev_df.iloc[tr_idx], y_all[tr_idx], dev_df.iloc[va_idx]
                )
                metrics = compute_classification_metrics(
                    y_all[va_idx],
                    y_prob,
                    n_bins=cfg.calibration.ece_n_bins,
                    ece_strategy=cfg.calibration.ece_strategy,
                )
                rows.append(
                    {
                        "feature_set": feature_set,
                        "model": model_name,
                        "seed": seed,
                        "fold": fold_idx,
                        "best_params": tune_result["best_params"],
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)
