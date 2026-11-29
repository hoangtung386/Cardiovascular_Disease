"""Phase P6 pipeline: subgroup fairness, equalized odds, and coverage trade-offs."""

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
from src.evaluation.subgroups import (
    assign_subgroup_labels,
    compute_fairness_gaps,
    compute_subgroup_metrics,
    encode_group_pair,
)
from src.models.registry import build_model_pipeline
from src.pipelines.common import (
    assert_cal_conf_disjoint,
    load_dev_cohort,
    split_fit_cal_conf,
)
from src.reporting.plots import plot_p6_subgroup_fairness
from src.uncertainty.calibration import build_calibrator
from src.uncertainty.mondrian import mondrian_conformal
from src.uncertainty.split_conformal import (
    calibrate_quantile,
    conformal_predict_sets,
    evaluate_prediction_sets,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.core.config import BenchmarkConfig
    from src.core.types import VariantName

logger = get_logger(__name__)


def run_p6_subgroups(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
    variants: Sequence[VariantName] = ("CLEAN",),
    model_name: str = "lightgbm",
    seeds: Sequence[int] | None = None,
    max_folds: int | None = None,
) -> dict[str, Any]:
    """Audit subgroup equalized-odds, calibration ECE, and coverage trade-offs."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    base_seed = cfg.base.project.random_seed
    set_global_seed(base_seed)

    active_seeds = tuple(seeds) if seeds is not None else cfg.base.splits.seeds
    n_folds = cfg.base.splits.n_folds
    alpha = round(1.0 - cfg.conformal.coverage_targets[0], 6)

    subgroup_rows: list[pd.DataFrame] = []
    gap_rows: list[pd.DataFrame] = []
    tradeoff_rows: list[dict[str, Any]] = []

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
                prob_cal = pipe.predict_proba(cal_df)[:, 1]
                prob_conf_raw = pipe.predict_proba(conf_df)[:, 1]
                prob_val_raw = pipe.predict_proba(va_df)[:, 1]

                calibrator = build_calibrator("platt").fit(y_cal, prob_cal)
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

                sub_metrics = compute_subgroup_metrics(
                    y_val,
                    prob_val[:, 1],
                    sub_val,
                    group_columns=cfg.base.subgroups.group_columns,
                    n_bins=cfg.calibration.ece_n_bins,
                    ece_strategy=cfg.calibration.ece_strategy,
                )
                sub_metrics["variant"] = variant
                sub_metrics["seed"] = seed
                sub_metrics["fold"] = fold_idx
                subgroup_rows.append(sub_metrics)

                gaps = compute_fairness_gaps(sub_metrics)
                gaps["variant"] = variant
                gaps["seed"] = seed
                gaps["fold"] = fold_idx
                gap_rows.append(gaps)

                q_split = calibrate_quantile(
                    y_conf, prob_conf, method="LAC", alpha=alpha
                )
                split_sets = conformal_predict_sets(
                    prob_val, q_hat=q_split, method="LAC"
                )
                split_metrics = evaluate_prediction_sets(y_val, split_sets)

                for axis in cfg.base.subgroups.group_columns:
                    cal_codes, val_codes, _ = encode_group_pair(
                        sub_conf[axis], sub_val[axis]
                    )
                    mon = mondrian_conformal(
                        y_cal=y_conf,
                        y_prob_cal=prob_conf,
                        groups_cal=cal_codes,
                        y_test=y_val,
                        y_prob_test=prob_val,
                        groups_test=val_codes,
                        method="LAC",
                        alpha=alpha,
                        seed=seed,
                        min_group_size=cfg.conformal.mondrian_min_group_size,
                    )
                    split_covs = [
                        evaluate_prediction_sets(
                            y_val[val_codes == group],
                            [split_sets[i] for i in np.flatnonzero(val_codes == group)],
                        )["coverage"]
                        for group in np.unique(val_codes)
                    ]
                    tradeoff_rows.append(
                        {
                            "variant": variant,
                            "seed": seed,
                            "fold": fold_idx,
                            "group_axis": axis,
                            "split_coverage_gap": float(
                                max(split_covs) - min(split_covs)
                            ),
                            "split_mean_set_size": split_metrics["mean_set_size"],
                            "mondrian_coverage_gap": float(mon["coverage_gap"]),
                            "mondrian_mean_set_size": float(
                                mon["metrics"]["mean_set_size"]
                            ),
                            "n_fallback_groups": int(
                                sum(
                                    1
                                    for status in mon["per_group_status"].values()
                                    if status == "fallback_marginal"
                                )
                            ),
                        }
                    )

    sub_df = pd.concat(subgroup_rows, ignore_index=True)
    gap_df = pd.concat(gap_rows, ignore_index=True)
    tradeoff_df = pd.DataFrame(tradeoff_rows)

    sub_summary = summarize_repeated_cv_metrics(
        sub_df,
        group_cols=("variant", "group_axis", "group_value"),
        metric_cols=("auc", "ece", "mce", "brier", "tpr", "fpr"),
        n_bootstrap=cfg.c3.significance.n_bootstrap,
        seed=base_seed,
    )
    gap_summary = summarize_repeated_cv_metrics(
        gap_df,
        group_cols=("variant", "group_axis"),
        metric_cols=(
            "equalized_odds_tpr_gap",
            "equalized_odds_fpr_gap",
            "equalized_odds_max_gap",
            "max_ece_gap",
        ),
        n_bootstrap=cfg.c3.significance.n_bootstrap,
        seed=base_seed,
    )
    tradeoff_summary = summarize_repeated_cv_metrics(
        tradeoff_df,
        group_cols=("variant", "group_axis"),
        metric_cols=(
            "split_coverage_gap",
            "mondrian_coverage_gap",
            "split_mean_set_size",
            "mondrian_mean_set_size",
        ),
        n_bootstrap=cfg.c3.significance.n_bootstrap,
        seed=base_seed,
    )

    out_dir = Path(cfg.base.outputs.p6_dir)
    save_dataframe_csv(sub_df, out_dir / "p6_subgroup_metrics.csv")
    save_dataframe_csv(sub_summary, out_dir / "p6_subgroup_summary.csv")
    save_dataframe_csv(gap_df, out_dir / "p6_fairness_gaps.csv")
    save_dataframe_csv(gap_summary, out_dir / "p6_fairness_gaps_summary.csv")
    save_dataframe_csv(tradeoff_df, out_dir / "p6_coverage_fairness_tradeoff.csv")
    save_dataframe_csv(tradeoff_summary, out_dir / "p6_coverage_fairness_summary.csv")

    fig_path = plot_p6_subgroup_fairness(
        sub_summary, Path(cfg.base.outputs.figures_dir) / "p6"
    )
    payload = {
        "fairness_gaps_summary": gap_summary.to_dict(orient="records"),
        "coverage_fairness_summary": tradeoff_summary.to_dict(orient="records"),
        "figures": [fig_path],
    }
    save_json_with_provenance(
        payload,
        out_dir / "p6_summary.json",
        seed=base_seed,
        config=cfg.to_hashable_dict(),
    )
    logger.info("Phase P6 subgroup audit completed. Saved to %s", out_dir)
    return payload
