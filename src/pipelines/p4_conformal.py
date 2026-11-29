"""Phase P4 pipeline: Split/Mondrian conformal, MAPIE cross-check & selective."""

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
from src.evaluation.subgroups import assign_subgroup_labels, encode_group_pair
from src.models.registry import build_model_pipeline
from src.pipelines.common import load_dev_cohort
from src.reporting.plots import plot_p4_conformal_and_selective
from src.uncertainty.calibration import build_calibrator
from src.uncertainty.mondrian import mondrian_conformal
from src.uncertainty.selective import (
    compute_aurc,
    compute_risk_coverage_curve,
    evaluate_selective_targets,
)
from src.uncertainty.split_conformal import (
    calibrate_quantile,
    conformal_predict_sets,
    cross_check_with_mapie,
    evaluate_prediction_sets,
)

if TYPE_CHECKING:
    from src.core.config import BenchmarkConfig

logger = get_logger(__name__)


def run_p4_conformal(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
    model_name: str = "lightgbm",
) -> dict[str, Any]:
    """Run split conformal (LAC/APS), Mondrian conformal, MAPIE parity & abstain."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    seed = cfg.base.project.random_seed
    set_global_seed(seed)

    dev_df = load_dev_cohort(cfg, "CLEAN", data_path=data_path)
    tr_idx, va_idx = generate_grouped_cv_folds(
        dev_df, n_splits=cfg.base.splits.n_folds, seed=seed
    )[0]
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

    # Calibrate with Platt before conformal scoring to preserve ranking & calibration.
    calibrator = build_calibrator("platt").fit(y_cal, prob_cal_raw)
    prob_cal_mat = to_binary_prob_matrix(calibrator.predict_proba(prob_cal_raw))
    prob_val_mat = to_binary_prob_matrix(calibrator.predict_proba(prob_val_raw))

    sub_cal = assign_subgroup_labels(cal_df, subgroup_config=cfg.base.subgroups)
    sub_val = assign_subgroup_labels(va_df, subgroup_config=cfg.base.subgroups)

    split_rows: list[dict[str, Any]] = []
    mondrian_rows: list[dict[str, Any]] = []
    mapie_checks: list[dict[str, Any]] = []

    for target_cov in cfg.conformal.coverage_targets:
        alpha = round(1.0 - target_cov, 6)
        for method in cfg.conformal.methods:
            randomized = cfg.conformal.aps.randomized if method == "APS" else False
            allow_empty = cfg.conformal.aps.allow_empty if method == "APS" else False

            q_hat = calibrate_quantile(
                y_cal,
                prob_cal_mat,
                method=method,
                alpha=alpha,
                randomized=randomized,
                seed=seed,
            )
            split_sets = conformal_predict_sets(
                prob_val_mat,
                q_hat=q_hat,
                method=method,
                randomized=randomized,
                allow_empty=allow_empty,
                seed=seed,
            )
            split_m = evaluate_prediction_sets(y_val, split_sets)
            split_rows.append(
                {
                    "target_coverage": target_cov,
                    "method": method,
                    "q_hat": q_hat,
                    **split_m,
                }
            )

            if (
                cfg.conformal.cross_check_enabled
                and cfg.conformal.cross_check_library.upper() == "MAPIE"
                and method == "LAC"
            ):
                parity = cross_check_with_mapie(
                    pipe,
                    cal_df,
                    y_cal,
                    va_df,
                    y_val,
                    method=method,
                    alpha=alpha,
                    seed=seed,
                )
                mapie_checks.append(
                    {"target_coverage": target_cov, "method": method, **parity}
                )

            if cfg.conformal.mondrian_enabled and method == "LAC":
                for axis in cfg.base.subgroups.group_columns:
                    grp_cal_codes, grp_val_codes, inv_map = encode_group_pair(
                        sub_cal[axis], sub_val[axis]
                    )
                    mon_res = mondrian_conformal(
                        y_cal=y_cal,
                        y_prob_cal=prob_cal_mat,
                        groups_cal=grp_cal_codes,
                        y_test=y_val,
                        y_prob_test=prob_val_mat,
                        groups_test=grp_val_codes,
                        method=method,
                        alpha=alpha,
                        seed=seed,
                    )
                    for g_code_str, g_metrics in mon_res["per_group_metrics"].items():
                        g_idx = grp_val_codes == int(g_code_str)
                        split_grp_sets = [split_sets[i] for i in np.flatnonzero(g_idx)]
                        split_grp_m = evaluate_prediction_sets(
                            y_val[g_idx], split_grp_sets
                        )
                        mondrian_rows.append(
                            {
                                "target_coverage": target_cov,
                                "method": method,
                                "group_axis": axis,
                                "group_value": inv_map[int(g_code_str)],
                                "split_coverage": split_grp_m["coverage"],
                                "split_mean_set_size": split_grp_m["mean_set_size"],
                                "mondrian_coverage": g_metrics["coverage"],
                                "mondrian_mean_set_size": g_metrics["mean_set_size"],
                                "mondrian_singleton_rate": g_metrics["singleton_rate"],
                            }
                        )

    risk_cov_df = compute_risk_coverage_curve(y_val, prob_val_mat[:, 1])
    aurc = compute_aurc(risk_cov_df)
    selective_targets = evaluate_selective_targets(
        y_val,
        prob_val_mat[:, 1],
        risk_targets=cfg.conformal.selective_risk_targets,
    )

    split_df = pd.DataFrame(split_rows)
    mondrian_df = pd.DataFrame(mondrian_rows)
    mapie_df = pd.DataFrame(mapie_checks)

    out_dir = Path(cfg.base.outputs.p4_dir)
    save_dataframe_csv(split_df, out_dir / "p4_split_conformal.csv")
    save_dataframe_csv(mondrian_df, out_dir / "p4_mondrian_conformal.csv")
    save_dataframe_csv(risk_cov_df, out_dir / "p4_risk_coverage_curve.csv")
    if not mapie_df.empty:
        save_dataframe_csv(mapie_df, out_dir / "p4_mapie_crosscheck.csv")

    figs = plot_p4_conformal_and_selective(
        risk_cov_df, mondrian_df, Path(cfg.base.outputs.figures_dir) / "p4"
    )
    payload = {
        "split_conformal": split_rows,
        "mapie_crosscheck": mapie_checks,
        "aurc": aurc,
        "selective_targets": selective_targets,
        "figures": figs,
    }
    save_json_with_provenance(
        payload,
        out_dir / "p4_summary.json",
        seed=seed,
        config=cfg.to_hashable_dict(),
    )
    logger.info("Phase P4 conformal & selective prediction saved to %s", out_dir)
    return payload
