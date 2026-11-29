"""Phase P3 pipeline: Post-hoc probability calibration & reliability analysis."""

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
    reliability_diagram_data,
    summarize_repeated_cv_metrics,
)
from src.evaluation.subgroups import assign_subgroup_labels, compute_subgroup_metrics
from src.models.registry import build_model_pipeline
from src.pipelines.common import load_dev_cohort
from src.reporting.plots import plot_p3_reliability_diagrams
from src.uncertainty.calibration import build_calibrator

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.core.config import BenchmarkConfig
    from src.core.types import VariantName

logger = get_logger(__name__)


def run_p3_calibration(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
    variants: Sequence[VariantName] | None = None,
    model_name: str = "lightgbm",
) -> dict[str, Any]:
    """Evaluate Platt, Isotonic, Temperature, and Beta calibration via grouped CV."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    seed = cfg.base.project.random_seed
    set_global_seed(seed)

    active_variants = tuple(variants) if variants is not None else cfg.models.variants
    cal_fraction = cfg.base.splits.cal_fraction_within_train
    n_folds = cfg.base.splits.n_folds

    fold_rows: list[dict[str, Any]] = []
    subgroup_rows: list[pd.DataFrame] = []
    reliability_curves: dict[str, list[tuple[float, float, int]]] = {}

    for variant in active_variants:
        dev_df = load_dev_cohort(cfg, variant, data_path=data_path)
        folds = generate_grouped_cv_folds(dev_df, n_splits=n_folds, seed=seed)

        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            tr_df = dev_df.iloc[tr_idx].reset_index(drop=True)
            va_df = dev_df.iloc[va_idx].reset_index(drop=True)
            fit_df, cal_df = split_train_calibration_grouped(
                tr_df, cal_fraction=cal_fraction, seed=seed + fold_idx
            )

            pipe = build_model_pipeline(model_name, "engineered", seed=seed)
            pipe.fit(fit_df, fit_df[TARGET_COL].to_numpy(dtype=np.int64))

            p_cal_raw = pipe.predict_proba(cal_df)[:, 1]
            y_cal = cal_df[TARGET_COL].to_numpy(dtype=np.int64)
            p_val_raw = pipe.predict_proba(va_df)[:, 1]
            y_val = va_df[TARGET_COL].to_numpy(dtype=np.int64)

            prob_map: dict[str, np.ndarray] = {"uncalibrated": p_val_raw}
            for cal_method in cfg.calibration.methods:
                calibrator = build_calibrator(cal_method)
                calibrator.fit(y_cal, p_cal_raw)
                prob_map[cal_method] = calibrator.predict_proba(p_val_raw)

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
                        "fold": fold_idx,
                        **metrics,
                    }
                )

            if variant == "CLEAN" and fold_idx == 0:
                subgroups_val = assign_subgroup_labels(
                    va_df, subgroup_config=cfg.base.subgroups
                )
                for method_label, probs in prob_map.items():
                    reliability_curves[method_label] = reliability_diagram_data(
                        y_val, probs, n_bins=cfg.calibration.reliability_n_bins
                    )
                    sub_m = compute_subgroup_metrics(
                        y_val,
                        probs,
                        subgroups_val,
                        group_columns=cfg.base.subgroups.group_columns,
                        n_bins=cfg.calibration.ece_n_bins,
                        ece_strategy=cfg.calibration.ece_strategy,
                    )
                    sub_m["calibrator"] = method_label
                    subgroup_rows.append(sub_m)

    per_fold_df = pd.DataFrame(fold_rows)
    summary_df = summarize_repeated_cv_metrics(
        per_fold_df,
        group_cols=("variant", "model", "calibrator"),
        metric_cols=("auc", "brier", "log_loss", "ece"),
        seed=seed,
    )
    subgroup_cal_df = (
        pd.concat(subgroup_rows, ignore_index=True) if subgroup_rows else pd.DataFrame()
    )

    out_dir = Path(cfg.base.outputs.p3_dir)
    save_dataframe_csv(per_fold_df, out_dir / "p3_per_fold_calibration.csv")
    save_dataframe_csv(summary_df, out_dir / "p3_calibration_summary.csv")
    if not subgroup_cal_df.empty:
        save_dataframe_csv(subgroup_cal_df, out_dir / "p3_subgroup_calibration.csv")

    fig_path = plot_p3_reliability_diagrams(
        reliability_curves, Path(cfg.base.outputs.figures_dir) / "p3"
    )
    payload = {
        "summary": summary_df.to_dict(orient="records"),
        "target_ece_threshold": cfg.calibration.target_ece_threshold,
        "figures": [fig_path],
    }
    save_json_with_provenance(
        payload,
        out_dir / "p3_summary.json",
        seed=seed,
        config=cfg.to_hashable_dict(),
    )
    logger.info("Phase P3 calibration completed. Saved to %s", out_dir)
    return payload
