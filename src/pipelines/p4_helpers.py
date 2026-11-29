"""Helper collectors for Phase P4 conformal diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from src.evaluation.subgroups import encode_group_pair
from src.uncertainty.mondrian import mondrian_conformal
from src.uncertainty.split_conformal import evaluate_prediction_sets

if TYPE_CHECKING:
    import pandas as pd

    from src.core.config import BenchmarkConfig
    from src.core.types import ConformalMethod, VariantName

__all__ = ["collect_label_rows", "collect_mondrian_rows"]


def collect_label_rows(
    rows: list[dict[str, Any]],
    *,
    variant: VariantName,
    seed: int,
    fold_idx: int,
    target_cov: float,
    method: ConformalMethod,
    y_conf: np.ndarray,
    prob_conf: np.ndarray,
    y_val: np.ndarray,
    prob_val: np.ndarray,
    split_sets: list[set[int]],
) -> None:
    """Add label-conditional coverage diagnostics (Mondrian by true label)."""
    result = mondrian_conformal(
        y_cal=y_conf,
        y_prob_cal=prob_conf,
        groups_cal=y_conf,
        y_test=y_val,
        y_prob_test=prob_val,
        groups_test=y_val,
        method=method,
        alpha=round(1.0 - target_cov, 6),
        seed=seed,
        min_group_size=2,
    )
    for group_str, group_metrics in result["per_group_metrics"].items():
        group_code = int(group_str)
        mask = y_val == group_code
        split_group = evaluate_prediction_sets(
            y_val[mask], [split_sets[i] for i in np.flatnonzero(mask)]
        )
        rows.append(
            {
                "variant": variant,
                "seed": seed,
                "fold": fold_idx,
                "target_coverage": target_cov,
                "method": method,
                "group_axis": "label",
                "group_value": str(group_code),
                "group_code": group_code,
                "n_cal_group": result["per_group_n_cal"].get(group_code, 0),
                "q_hat_group": result["per_group_q_hat"].get(group_code),
                "status": result["per_group_status"].get(group_code, "unknown"),
                "split_coverage": split_group["coverage"],
                "split_mean_set_size": split_group["mean_set_size"],
                "mondrian_coverage": group_metrics["coverage"],
                "mondrian_mean_set_size": group_metrics["mean_set_size"],
                "mondrian_singleton_rate": group_metrics["singleton_rate"],
                "coverage_gap_vs_target": group_metrics["coverage_gap_vs_target"],
                "set_size_delta_vs_marginal": group_metrics[
                    "set_size_delta_vs_marginal"
                ],
            }
        )


def collect_mondrian_rows(
    rows: list[dict[str, Any]],
    *,
    variant: VariantName,
    seed: int,
    fold_idx: int,
    target_cov: float,
    method: ConformalMethod,
    y_conf: np.ndarray,
    prob_conf: np.ndarray,
    y_val: np.ndarray,
    prob_val: np.ndarray,
    sub_conf: pd.DataFrame,
    sub_val: pd.DataFrame,
    split_sets: list[set[int]],
    cfg: BenchmarkConfig,
) -> None:
    """Add demographic/BP Mondrian coverage rows for every configured axis."""
    for axis in cfg.base.subgroups.group_columns:
        cal_codes, val_codes, inv_map = encode_group_pair(sub_conf[axis], sub_val[axis])
        result = mondrian_conformal(
            y_cal=y_conf,
            y_prob_cal=prob_conf,
            groups_cal=cal_codes,
            y_test=y_val,
            y_prob_test=prob_val,
            groups_test=val_codes,
            method=method,
            alpha=round(1.0 - target_cov, 6),
            seed=seed,
            min_group_size=cfg.conformal.mondrian_min_group_size,
        )
        for group_code_str, group_metrics in result["per_group_metrics"].items():
            group_code = int(group_code_str)
            group_rows = val_codes == group_code
            split_group_sets = [split_sets[i] for i in np.flatnonzero(group_rows)]
            split_group_metrics = evaluate_prediction_sets(
                y_val[group_rows], split_group_sets
            )
            rows.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "fold": fold_idx,
                    "target_coverage": target_cov,
                    "method": method,
                    "group_axis": axis,
                    "group_value": inv_map[group_code],
                    "group_code": group_code,
                    "n_cal_group": result["per_group_n_cal"].get(group_code, 0),
                    "q_hat_group": result["per_group_q_hat"].get(group_code),
                    "status": result["per_group_status"].get(group_code, "unknown"),
                    "split_coverage": split_group_metrics["coverage"],
                    "split_mean_set_size": split_group_metrics["mean_set_size"],
                    "mondrian_coverage": group_metrics["coverage"],
                    "mondrian_mean_set_size": group_metrics["mean_set_size"],
                    "mondrian_singleton_rate": group_metrics["singleton_rate"],
                    "coverage_gap_vs_target": group_metrics["coverage_gap_vs_target"],
                    "set_size_delta_vs_marginal": group_metrics[
                        "set_size_delta_vs_marginal"
                    ],
                }
            )
