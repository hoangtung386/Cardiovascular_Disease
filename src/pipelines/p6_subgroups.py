"""Phase P6 pipeline: Subgroup fairness, equalized-odds & coverage trade-offs."""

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
from src.data.splitter import (
    generate_grouped_cv_folds,
    split_train_calibration_grouped,
)
from src.evaluation.subgroups import (
    assign_subgroup_labels,
    compute_fairness_gaps,
    compute_subgroup_metrics,
    encode_group_pair,
)
from src.models.registry import build_model_pipeline
from src.pipelines.common import load_dev_cohort
from src.reporting.plots import plot_p6_subgroup_fairness
from src.uncertainty.calibration import build_calibrator
from src.uncertainty.mondrian import mondrian_conformal
from src.uncertainty.split_conformal import (
    calibrate_quantile,
    conformal_predict_sets,
    evaluate_prediction_sets,
)

if TYPE_CHECKING:
    from src.core.config import BenchmarkConfig

logger = get_logger(__name__)


def run_p6_subgroups(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
    model_name: str = "lightgbm",
) -> dict[str, Any]:
    """Audit subgroup equalized-odds, calibration ECE, and coverage trade-offs."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    seed = cfg.base.project.random_seed
    set_global_seed(seed)

    dev_df = load_dev_cohort(cfg, "CLEAN", data_path=data_path)
    folds = generate_grouped_cv_folds(
        dev_df, n_splits=cfg.base.splits.n_folds, seed=seed
    )

    tr_idx, va_idx = folds[0]
    tr_df = dev_df.iloc[tr_idx].reset_index(drop=True)
    va_df = dev_df.iloc[va_idx].reset_index(drop=True)
    fit_df, cal_df = split_train_calibration_grouped(
        tr_df, cal_fraction=cfg.base.splits.cal_fraction_within_train, seed=seed
    )

    pipe = build_model_pipeline(model_name, "engineered", seed=seed)
    pipe.fit(fit_df, fit_df[TARGET_COL].to_numpy(dtype=np.int64))

    y_cal = cal_df[TARGET_COL].to_numpy(dtype=np.int64)
    y_val = va_df[TARGET_COL].to_numpy(dtype=np.int64)
    prob_cal_raw = pipe.predict_proba(cal_df)[:, 1]
    prob_val_raw = pipe.predict_proba(va_df)[:, 1]

    calibrator = build_calibrator("platt").fit(y_cal, prob_cal_raw)
    prob_cal = calibrator.predict_proba(prob_cal_raw)
    prob_val = calibrator.predict_proba(prob_val_raw)

    sub_cal = assign_subgroup_labels(cal_df, subgroup_config=cfg.base.subgroups)
    sub_val = assign_subgroup_labels(va_df, subgroup_config=cfg.base.subgroups)

    subgroup_df = compute_subgroup_metrics(
        y_val,
        prob_val,
        sub_val,
        group_columns=cfg.base.subgroups.group_columns,
        n_bins=cfg.calibration.ece_n_bins,
        ece_strategy=cfg.calibration.ece_strategy,
    )
    gaps_df = compute_fairness_gaps(subgroup_df)

    # Coverage-fairness vs set-size trade-off at target coverage 90%.
    alpha = 0.10
    prob_cal_mat = to_binary_prob_matrix(prob_cal)
    prob_val_mat = to_binary_prob_matrix(prob_val)
    q_split = calibrate_quantile(y_cal, prob_cal_mat, method="LAC", alpha=alpha)
    split_sets = conformal_predict_sets(prob_val_mat, q_hat=q_split, method="LAC")

    tradeoff_rows: list[dict[str, Any]] = []
    for axis in cfg.base.subgroups.group_columns:
        cal_codes, val_codes, _ = encode_group_pair(sub_cal[axis], sub_val[axis])
        mon = mondrian_conformal(
            y_cal=y_cal,
            y_prob_cal=prob_cal_mat,
            groups_cal=cal_codes,
            y_test=y_val,
            y_prob_test=prob_val_mat,
            groups_test=val_codes,
            method="LAC",
            alpha=alpha,
            seed=seed,
        )
        split_covs = [
            evaluate_prediction_sets(
                y_val[val_codes == g],
                [split_sets[i] for i in np.flatnonzero(val_codes == g)],
            )["coverage"]
            for g in np.unique(val_codes)
        ]
        tradeoff_rows.append(
            {
                "group_axis": axis,
                "split_coverage_gap": float(max(split_covs) - min(split_covs)),
                "split_mean_set_size": float(
                    evaluate_prediction_sets(y_val, split_sets)["mean_set_size"]
                ),
                "mondrian_coverage_gap": float(mon["coverage_gap"]),
                "mondrian_mean_set_size": float(mon["metrics"]["mean_set_size"]),
            }
        )
    tradeoff_df = pd.DataFrame(tradeoff_rows)

    out_dir = Path(cfg.base.outputs.p6_dir)
    save_dataframe_csv(subgroup_df, out_dir / "p6_subgroup_metrics.csv")
    save_dataframe_csv(gaps_df, out_dir / "p6_fairness_gaps.csv")
    save_dataframe_csv(tradeoff_df, out_dir / "p6_coverage_fairness_tradeoff.csv")

    fig_path = plot_p6_subgroup_fairness(
        subgroup_df, Path(cfg.base.outputs.figures_dir) / "p6"
    )
    payload = {
        "fairness_gaps": gaps_df.to_dict(orient="records"),
        "coverage_fairness_tradeoff": tradeoff_rows,
        "figures": [fig_path],
    }
    save_json_with_provenance(
        payload,
        out_dir / "p6_summary.json",
        seed=seed,
        config=cfg.to_hashable_dict(),
    )
    logger.info("Phase P6 subgroup audit completed. Saved to %s", out_dir)
    return payload
