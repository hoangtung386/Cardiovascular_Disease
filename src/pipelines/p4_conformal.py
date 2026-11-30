"""Phase P4: split/Mondrian conformal, MAPIE parity, and selective prediction."""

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
from src.core.types import to_binary_prob_matrix
from src.data.splitter import generate_grouped_cv_folds
from src.evaluation.metrics import summarize_repeated_cv_metrics
from src.evaluation.subgroups import assign_subgroup_labels
from src.models.registry import build_model_pipeline
from src.pipelines.common import (
    assert_cal_conf_disjoint,
    load_dev_cohort,
    split_fit_cal_conf,
)
from src.pipelines.p4_helpers import collect_label_rows, collect_mondrian_rows
from src.reporting.plots import plot_p4_conformal_and_selective
from src.uncertainty.calibration import build_calibrator
from src.uncertainty.selective import (
    compute_aurc,
    compute_risk_coverage_curve,
    evaluate_selective_targets,
    evaluate_singleton_selective,
    risk_at_fixed_coverage,
)
from src.uncertainty.split_conformal import (
    calibrate_quantile,
    conformal_predict_sets,
    cross_check_with_mapie,
    evaluate_prediction_sets,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.core.config import BenchmarkConfig
    from src.core.types import ConfidenceMethod, VariantName

logger = get_logger(__name__)

_CONFORMAL_METRICS: tuple[str, ...] = (
    "coverage",
    "mean_set_size",
    "singleton_rate",
    "doubleton_rate",
    "empty_rate",
)


def run_p4_conformal(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
    variants: Sequence[VariantName] = ("CLEAN",),
    model_name: str = "lightgbm",
    seeds: Sequence[int] | None = None,
    max_folds: int | None = None,
) -> dict[str, Any]:
    """Run split conformal, Mondrian conformal, MAPIE parity, and selective abstain."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    base_seed = cfg.base.project.random_seed
    set_global_seed(base_seed)

    active_seeds = tuple(seeds) if seeds is not None else cfg.base.splits.seeds
    n_folds = cfg.base.splits.n_folds

    split_rows: list[dict[str, Any]] = []
    mondrian_rows: list[dict[str, Any]] = []
    mapie_rows: list[dict[str, Any]] = []
    selective_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []
    singleton_rows: list[dict[str, Any]] = []
    risk_coverage_frames: list[pd.DataFrame] = []

    for variant in variants:
        dev_df = load_dev_cohort(cfg, variant, data_path=data_path)
        for seed in active_seeds:
            folds = generate_grouped_cv_folds(dev_df, n_splits=n_folds, seed=seed)
            for fold_idx, (tr_idx, va_idx) in enumerate(folds):
                if max_folds is not None and fold_idx >= max_folds:
                    break
                tr_df = dev_df.iloc[tr_idx].reset_index(drop=True)
                va_df = dev_df.iloc[va_idx].reset_index(drop=True)
                fit_df, cal_df, conf_df = split_fit_cal_conf(
                    tr_df, cfg, seed=seed + fold_idx
                )
                assert_cal_conf_disjoint(
                    cal_df,
                    conf_df,
                    enabled=cfg.base.project.strict_validity_checks,
                )

                pipe = build_model_pipeline(model_name, "engineered", seed=seed)
                pipe.fit(fit_df, fit_df[TARGET_COL].to_numpy(dtype=np.int64))

                y_cal = cal_df[TARGET_COL].to_numpy(dtype=np.int64)
                y_conf = conf_df[TARGET_COL].to_numpy(dtype=np.int64)
                y_val = va_df[TARGET_COL].to_numpy(dtype=np.int64)
                prob_cal_raw = pipe.predict_proba(cal_df)[:, 1]
                prob_conf_raw = pipe.predict_proba(conf_df)[:, 1]
                prob_val_raw = pipe.predict_proba(va_df)[:, 1]

                calibrator = build_calibrator("platt").fit(y_cal, prob_cal_raw)
                prob_conf = to_binary_prob_matrix(
                    calibrator.predict_proba(prob_conf_raw)
                )
                prob_val = to_binary_prob_matrix(calibrator.predict_proba(prob_val_raw))

                sub_conf = assign_subgroup_labels(
                    conf_df, subgroup_config=cfg.base.subgroups
                )
                sub_val = assign_subgroup_labels(
                    va_df, subgroup_config=cfg.base.subgroups
                )

                for target_cov in cfg.conformal.coverage_targets:
                    alpha = round(1.0 - target_cov, 6)
                    for method in cfg.conformal.methods:
                        randomized = (
                            cfg.conformal.aps.randomized if method == "APS" else False
                        )
                        allow_empty = (
                            cfg.conformal.aps.allow_empty if method == "APS" else False
                        )

                        q_hat = calibrate_quantile(
                            y_conf,
                            prob_conf,
                            method=method,
                            alpha=alpha,
                            randomized=randomized,
                            seed=seed,
                        )
                        split_sets = conformal_predict_sets(
                            prob_val,
                            q_hat=q_hat,
                            method=method,
                            randomized=randomized,
                            allow_empty=allow_empty,
                            seed=seed,
                        )
                        split_metrics = evaluate_prediction_sets(y_val, split_sets)
                        split_rows.append(
                            {
                                "variant": variant,
                                "model": model_name,
                                "seed": seed,
                                "fold": fold_idx,
                                "target_coverage": target_cov,
                                "method": method,
                                "q_hat": q_hat,
                                **split_metrics,
                                "coverage_gap_vs_target": (
                                    split_metrics["coverage"] - target_cov
                                ),
                            }
                        )

                        if (
                            cfg.conformal.cross_check_enabled
                            and cfg.conformal.cross_check_library.upper() == "MAPIE"
                            and method == "LAC"
                        ):
                            parity = cross_check_with_mapie(
                                pipe,
                                conf_df,
                                y_conf,
                                va_df,
                                y_val,
                                method=method,
                                alpha=alpha,
                                seed=seed,
                            )
                            mapie_rows.append(
                                {
                                    "variant": variant,
                                    "seed": seed,
                                    "fold": fold_idx,
                                    "target_coverage": target_cov,
                                    "method": method,
                                    **parity,
                                }
                            )

                        if cfg.conformal.mondrian_enabled and method == "LAC":
                            collect_mondrian_rows(
                                mondrian_rows,
                                variant=variant,
                                seed=seed,
                                fold_idx=fold_idx,
                                target_cov=target_cov,
                                method="LAC",
                                y_conf=y_conf,
                                prob_conf=prob_conf,
                                y_val=y_val,
                                prob_val=prob_val,
                                sub_conf=sub_conf,
                                sub_val=sub_val,
                                split_sets=split_sets,
                                cfg=cfg,
                            )
                            collect_label_rows(
                                mondrian_rows,
                                variant=variant,
                                seed=seed,
                                fold_idx=fold_idx,
                                target_cov=target_cov,
                                y_conf=y_conf,
                                prob_conf=prob_conf,
                                y_val=y_val,
                                prob_val=prob_val,
                                split_sets=split_sets,
                                min_group_size=cfg.conformal.mondrian_min_group_size,
                            )

                lac_sets = conformal_predict_sets(
                    prob_val,
                    q_hat=calibrate_quantile(
                        y_conf,
                        prob_conf,
                        method="LAC",
                        alpha=1.0 - cfg.conformal.coverage_targets[0],
                    ),
                    method="LAC",
                )
                set_sizes = np.array([len(item) for item in lac_sets], dtype=np.float64)
                singleton = evaluate_singleton_selective(y_val, lac_sets)
                singleton_rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "fold": fold_idx,
                        **singleton,
                    }
                )

                confidence_methods: tuple[ConfidenceMethod, ...] = (
                    "max_prob",
                    "margin",
                    "entropy",
                    "neg_set_size",
                    "random",
                )
                for confidence_method in confidence_methods:
                    curve = compute_risk_coverage_curve(
                        y_val,
                        prob_val[:, 1],
                        confidence_method=confidence_method,
                        set_sizes=set_sizes,
                        seed=seed,
                    )
                    risk_coverage_frames.append(
                        curve.assign(
                            variant=variant,
                            seed=seed,
                            fold=fold_idx,
                            method="LAC",
                            aurc=compute_aurc(curve),
                        )
                    )
                    fixed = risk_at_fixed_coverage(
                        y_val,
                        prob_val[:, 1],
                        coverages=cfg.conformal.selective_coverages,
                        confidence_method=confidence_method,
                        set_sizes=set_sizes,
                        seed=seed,
                    )
                    ranking_rows.extend(
                        {
                            "variant": variant,
                            "seed": seed,
                            "fold": fold_idx,
                            **record,
                        }
                        for record in fixed.to_dict(orient="records")
                    )

                selective_rows.extend(
                    {"variant": variant, "seed": seed, "fold": fold_idx, **record}
                    for record in evaluate_selective_targets(
                        y_val,
                        prob_val[:, 1],
                        risk_targets=cfg.conformal.selective_risk_targets,
                    )
                )

    split_df = pd.DataFrame(split_rows)
    mondrian_df = pd.DataFrame(mondrian_rows)
    mapie_df = pd.DataFrame(mapie_rows)
    selective_df = pd.DataFrame(selective_rows)
    ranking_df = pd.DataFrame(ranking_rows)
    singleton_df = pd.DataFrame(singleton_rows)
    risk_cov_df = (
        pd.concat(risk_coverage_frames, ignore_index=True)
        if risk_coverage_frames
        else pd.DataFrame()
    )

    split_summary = summarize_repeated_cv_metrics(
        split_df,
        group_cols=("variant", "model", "target_coverage", "method"),
        metric_cols=_CONFORMAL_METRICS,
        n_bootstrap=cfg.c3.significance.n_bootstrap,
        seed=base_seed,
    )
    mondrian_summary = (
        summarize_repeated_cv_metrics(
            mondrian_df,
            group_cols=("variant", "target_coverage", "group_axis", "group_value"),
            metric_cols=(
                "split_coverage",
                "split_mean_set_size",
                "mondrian_coverage",
                "mondrian_mean_set_size",
            ),
            n_bootstrap=cfg.c3.significance.n_bootstrap,
            seed=base_seed,
        )
        if not mondrian_df.empty
        else pd.DataFrame()
    )
    ranking_summary = (
        summarize_repeated_cv_metrics(
            ranking_df,
            group_cols=("variant", "method", "coverage"),
            metric_cols=("risk", "accuracy"),
            n_bootstrap=cfg.c3.significance.n_bootstrap,
            seed=base_seed,
        )
        if not ranking_df.empty
        else pd.DataFrame()
    )

    out_dir = Path(cfg.base.outputs.p4_dir)
    save_dataframe_csv(split_df, out_dir / "p4_split_conformal.csv")
    save_dataframe_csv(split_summary, out_dir / "p4_split_conformal_summary.csv")
    if not mondrian_df.empty:
        save_dataframe_csv(mondrian_df, out_dir / "p4_mondrian_conformal.csv")
        save_dataframe_csv(mondrian_summary, out_dir / "p4_mondrian_summary.csv")
    if not mapie_df.empty:
        save_dataframe_csv(mapie_df, out_dir / "p4_mapie_crosscheck.csv")
    if not selective_df.empty:
        save_dataframe_csv(selective_df, out_dir / "p4_selective_at_risk_target.csv")
    if not ranking_df.empty:
        save_dataframe_csv(ranking_df, out_dir / "p4_selective_rankings.csv")
        save_dataframe_csv(
            ranking_summary, out_dir / "p4_selective_rankings_summary.csv"
        )
    if not singleton_df.empty:
        save_dataframe_csv(singleton_df, out_dir / "p4_singleton_selective.csv")
    if not risk_cov_df.empty:
        save_dataframe_csv(risk_cov_df, out_dir / "p4_risk_coverage_curve.csv")

    figs = plot_p4_conformal_and_selective(
        risk_cov_df, mondrian_df, Path(cfg.base.outputs.figures_dir) / "p4"
    )
    payload = {
        "split_conformal_summary": split_summary.to_dict(orient="records"),
        "mondrian_summary": (
            mondrian_summary.to_dict(orient="records")
            if not mondrian_summary.empty
            else []
        ),
        "mapie_crosscheck": mapie_df.to_dict(orient="records"),
        "figures": figs,
    }
    save_json_with_provenance(
        payload,
        out_dir / "p4_summary.json",
        seed=base_seed,
        config=cfg.to_hashable_dict(),
    )
    logger.info("Phase P4 conformal & selective prediction saved to %s", out_dir)
    return payload
