"""Phase P3 pipeline: post-hoc probability calibration and reliability analysis."""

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
    generate_grouped_cv_folds,
    split_train_calibration_grouped,
)
from src.evaluation.metrics import (
    compute_classification_metrics,
    decision_curve,
    reliability_diagram_data,
    summarize_repeated_cv_metrics,
)
from src.evaluation.subgroups import assign_subgroup_labels, compute_subgroup_metrics
from src.models.registry import build_model_pipeline
from src.pipelines.common import load_dev_cohort
from src.reporting.plots import (
    plot_p3_dca,
    plot_p3_reliability_diagrams,
    plot_p3_subgroup_reliability,
)
from src.uncertainty.calibration import build_calibrator

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.core.config import BenchmarkConfig
    from src.core.types import VariantName

logger = get_logger(__name__)

_METRIC_COLS: tuple[str, ...] = (
    "auc",
    "brier",
    "log_loss",
    "ece",
    "mce",
    "calibration_slope",
    "calibration_intercept",
)


def run_p3_calibration(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
    variants: Sequence[VariantName] | None = None,
    seeds: Sequence[int] | None = None,
    model_name: str = "lightgbm",
    max_folds: int | None = None,
) -> dict[str, Any]:
    """Evaluate Platt, Isotonic, Temperature, and Beta calibration via repeated CV."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    base_seed = cfg.base.project.random_seed
    set_global_seed(base_seed)

    active_variants = tuple(variants) if variants is not None else cfg.models.variants
    active_seeds = tuple(seeds) if seeds is not None else cfg.base.splits.seeds
    cal_fraction = cfg.base.splits.cal_fraction_within_train
    n_folds = cfg.base.splits.n_folds

    fold_rows: list[dict[str, Any]] = []
    subgroup_rows: list[pd.DataFrame] = []
    reliability_curves: dict[str, list[tuple[float, float, int]]] = {}
    dca_rows: list[dict[str, Any]] = []
    subgroup_reliability_rows: list[dict[str, Any]] = []
    subgroup_reliability_curves: dict[
        str, dict[str, list[tuple[float, float, int]]]
    ] = {}
    primary_method = (
        "platt" if "platt" in cfg.calibration.methods else cfg.calibration.methods[0]
    )

    for variant in active_variants:
        dev_df = load_dev_cohort(cfg, variant, data_path=data_path)
        for seed in active_seeds:
            folds = generate_grouped_cv_folds(dev_df, n_splits=n_folds, seed=seed)
            for fold_idx, (tr_idx, va_idx) in enumerate(folds):
                if max_folds is not None and fold_idx >= max_folds:
                    break
                tr_df = dev_df.iloc[tr_idx].reset_index(drop=True)
                va_df = dev_df.iloc[va_idx].reset_index(drop=True)
                fit_df, cal_df = split_train_calibration_grouped(
                    tr_df, cal_fraction=cal_fraction, seed=seed + fold_idx
                )

                pipe = build_model_pipeline(model_name, "engineered", seed=seed)
                pipe.fit(fit_df, fit_df[TARGET_COL].to_numpy(dtype=np.int64))

                prob_cal_raw = pipe.predict_proba(cal_df)[:, 1]
                y_cal = cal_df[TARGET_COL].to_numpy(dtype=np.int64)
                prob_val_raw = pipe.predict_proba(va_df)[:, 1]
                y_val = va_df[TARGET_COL].to_numpy(dtype=np.int64)

                prob_map: dict[str, np.ndarray] = {"uncalibrated": prob_val_raw}
                for cal_method in cfg.calibration.methods:
                    calibrator = build_calibrator(cal_method)
                    calibrator.fit(y_cal, prob_cal_raw)
                    prob_map[cal_method] = calibrator.predict_proba(prob_val_raw)

                for method_label, probs in prob_map.items():
                    metrics = compute_classification_metrics(
                        y_val,
                        probs,
                        n_bins=cfg.calibration.ece_n_bins,
                        ece_strategy=cfg.calibration.ece_strategy,
                    )
                    fold_rows.append(
                        {
                            "variant": variant,
                            "model": model_name,
                            "calibrator": method_label,
                            "seed": seed,
                            "fold": fold_idx,
                            **metrics,
                        }
                    )
                    dca = decision_curve(y_val, probs)
                    dca_rows.extend(
                        {
                            "variant": variant,
                            "calibrator": method_label,
                            "seed": seed,
                            "fold": fold_idx,
                            **record,
                        }
                        for record in dca.to_dict(orient="records")
                    )

                is_first_seed = seed == active_seeds[0]
                if is_first_seed and fold_idx == 0:
                    subgroups_val = assign_subgroup_labels(
                        va_df, subgroup_config=cfg.base.subgroups
                    )
                    for method_label, probs in prob_map.items():
                        reliability_curves[f"{variant}:{method_label}"] = (
                            reliability_diagram_data(
                                y_val,
                                probs,
                                n_bins=cfg.calibration.reliability_n_bins,
                            )
                        )
                        sub_metrics = compute_subgroup_metrics(
                            y_val,
                            probs,
                            subgroups_val,
                            group_columns=cfg.base.subgroups.group_columns,
                            n_bins=cfg.calibration.ece_n_bins,
                            ece_strategy=cfg.calibration.ece_strategy,
                        )
                        sub_metrics["calibrator"] = method_label
                        sub_metrics["variant"] = variant
                        sub_metrics["seed"] = seed
                        sub_metrics["fold"] = fold_idx
                        subgroup_rows.append(sub_metrics)

                    primary_probs = prob_map[primary_method]
                    for axis in cfg.base.subgroups.group_columns:
                        axis_curves: dict[str, list[tuple[float, float, int]]] = {}
                        for group_value in sorted(
                            subgroups_val[axis].dropna().unique()
                        ):
                            mask = subgroups_val[axis].to_numpy() == group_value
                            if int(mask.sum()) < 20:
                                continue
                            points = reliability_diagram_data(
                                y_val[mask],
                                primary_probs[mask],
                                n_bins=min(
                                    cfg.calibration.reliability_n_bins,
                                    max(2, int(mask.sum()) // 20),
                                ),
                            )
                            axis_curves[str(group_value)] = points
                            subgroup_reliability_rows.extend(
                                {
                                    "variant": variant,
                                    "calibrator": primary_method,
                                    "group_axis": axis,
                                    "group_value": str(group_value),
                                    "mean_confidence": point[0],
                                    "empirical_rate": point[1],
                                    "n_rows": point[2],
                                }
                                for point in points
                            )
                        subgroup_reliability_curves[f"{variant}:{axis}"] = axis_curves

    per_fold_df = pd.DataFrame(fold_rows)
    summary_df = summarize_repeated_cv_metrics(
        per_fold_df,
        group_cols=("variant", "model", "calibrator"),
        metric_cols=_METRIC_COLS,
        n_bootstrap=cfg.c3.significance.n_bootstrap,
        seed=base_seed,
    )
    subgroup_cal_df = (
        pd.concat(subgroup_rows, ignore_index=True) if subgroup_rows else pd.DataFrame()
    )

    out_dir = Path(cfg.base.outputs.p3_dir)
    save_dataframe_csv(per_fold_df, out_dir / "p3_per_fold_calibration.csv")
    save_dataframe_csv(summary_df, out_dir / "p3_calibration_summary.csv")
    if not subgroup_cal_df.empty:
        save_dataframe_csv(subgroup_cal_df, out_dir / "p3_subgroup_calibration.csv")

    dca_df = pd.DataFrame(dca_rows)
    dca_summary = (
        dca_df.groupby(["variant", "calibrator", "threshold"], as_index=False)[
            ["net_benefit_model", "net_benefit_all", "net_benefit_none"]
        ].mean()
        if not dca_df.empty
        else pd.DataFrame()
    )
    if not dca_df.empty:
        save_dataframe_csv(dca_df, out_dir / "p3_dca.csv")
        save_dataframe_csv(dca_summary, out_dir / "p3_dca_summary.csv")
    subgroup_reliability_df = pd.DataFrame(subgroup_reliability_rows)
    if not subgroup_reliability_df.empty:
        save_dataframe_csv(
            subgroup_reliability_df, out_dir / "p3_subgroup_reliability.csv"
        )

    fig_path = plot_p3_reliability_diagrams(
        reliability_curves, Path(cfg.base.outputs.figures_dir) / "p3"
    )
    dca_path = plot_p3_dca(dca_summary, Path(cfg.base.outputs.figures_dir) / "p3")
    subgroup_rel_path = plot_p3_subgroup_reliability(
        subgroup_reliability_curves, Path(cfg.base.outputs.figures_dir) / "p3"
    )
    payload = {
        "summary": summary_df.to_dict(orient="records"),
        "target_ece_threshold": cfg.calibration.target_ece_threshold,
        "figures": [fig_path, dca_path, subgroup_rel_path],
    }
    save_json_with_provenance(
        payload,
        out_dir / "p3_summary.json",
        seed=base_seed,
        config=cfg.to_hashable_dict(),
    )
    logger.info("Phase P3 calibration completed. Saved to %s", out_dir)
    return payload
