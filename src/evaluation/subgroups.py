"""Subgroup labeling, group-level calibration/fairness, and equalized-odds gaps."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.core.constants import DAYS_PER_YEAR, SUBGROUP_COLUMNS
from src.core.types import (
    BinningStrategy,
    ensure_binary_labels,
    to_positive_probs,
)
from src.evaluation.classification import compute_classification_metrics
from src.features.engineering import compute_bp_stage

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

    from src.core.config import SubgroupConfig


def assign_subgroup_labels(
    df: pd.DataFrame,
    *,
    subgroup_config: SubgroupConfig | None = None,
    age_bins: Sequence[float] = (0.0, 45.0, 55.0, 120.0),
    age_labels: Sequence[str] = ("<45", "45-54", "55+"),
) -> pd.DataFrame:
    """Derive subgroup metadata columns (``sex``, ``age_band``, ``bp_group``)."""
    bins = list(subgroup_config.age_bins if subgroup_config is not None else age_bins)
    labels = list(
        subgroup_config.age_labels if subgroup_config is not None else age_labels
    )

    working = df.copy()
    if "age_years" not in working.columns:
        working["age_years"] = working["age"] / DAYS_PER_YEAR

    bp_stage = compute_bp_stage(working["ap_hi"], working["ap_lo"])
    bp_group = np.where(
        bp_stage <= 1,
        "Normotensive/Elevated",
        np.where(bp_stage == 2, "Stage1", "Stage2+"),
    )
    age_band = pd.cut(
        working["age_years"],
        bins=bins,
        labels=labels,
        right=False,
    ).astype(str)

    return pd.DataFrame(
        {
            "sex": (
                working["gender"]
                .map({1: "gender_1_F", 2: "gender_2_M"})
                .fillna("unknown")
            ),
            "age_band": age_band,
            "bp_group": bp_group,
        },
        index=working.index,
    )


def encode_group_pair(
    cal_series: pd.Series,
    eval_series: pd.Series,
) -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
    """Encode calibration and evaluation subgroup labels into shared integer codes.

    Unseen categories in ``eval_series`` receive code ``-1`` so downstream Mondrian
    prediction falls back cleanly to the marginal quantile.
    """
    categories = sorted(cal_series.astype(str).unique().tolist())
    mapping = {cat: idx for idx, cat in enumerate(categories)}
    inv_mapping = {idx: cat for cat, idx in mapping.items()}
    cal_codes = cal_series.astype(str).map(mapping).to_numpy(dtype=np.int64)
    eval_codes = (
        eval_series.astype(str).map(mapping).fillna(-1).to_numpy(dtype=np.int64)
    )
    return cal_codes, eval_codes, inv_mapping


def compute_subgroup_metrics(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    subgroups_df: pd.DataFrame,
    *,
    group_columns: Sequence[str] = SUBGROUP_COLUMNS,
    threshold: float = 0.5,
    n_bins: int = 15,
    ece_strategy: BinningStrategy = "adaptive",
) -> pd.DataFrame:
    """Compute per-subgroup discrimination, calibration, TPR, and FPR."""
    labels = ensure_binary_labels(y_true)
    probs = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    rows: list[dict[str, Any]] = []

    for col in group_columns:
        if col not in subgroups_df.columns:
            continue
        col_vals = subgroups_df[col].astype(str).to_numpy()
        for level in sorted(np.unique(col_vals).tolist()):
            mask = col_vals == level
            n_grp = int(mask.sum())
            if n_grp == 0:
                continue
            y_sub = labels[mask]
            p_sub = probs[mask]
            metrics = compute_classification_metrics(
                y_sub,
                p_sub,
                threshold=threshold,
                n_bins=min(n_bins, max(2, n_grp // 10)),
                ece_strategy=ece_strategy,
            )
            tpr = metrics["sensitivity"]
            fpr = 1.0 - metrics["specificity"]
            rows.append(
                {
                    "group_axis": col,
                    "group_value": level,
                    "n": n_grp,
                    "prevalence": float(y_sub.mean()),
                    "tpr": tpr,
                    "fpr": fpr,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def compute_fairness_gaps(subgroup_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize equalized-odds (TPR/FPR) and calibration (ECE) gaps per axis."""
    records: list[dict[str, Any]] = []
    for axis, grp in subgroup_df.groupby("group_axis", sort=False):
        tpr_gap = float(grp["tpr"].max() - grp["tpr"].min())
        fpr_gap = float(grp["fpr"].max() - grp["fpr"].min())
        ece_gap = float(grp["ece"].max() - grp["ece"].min())
        brier_gap = float(grp["brier"].max() - grp["brier"].min())
        records.append(
            {
                "group_axis": axis,
                "n_groups": len(grp),
                "equalized_odds_tpr_gap": tpr_gap,
                "equalized_odds_fpr_gap": fpr_gap,
                "equalized_odds_max_gap": max(tpr_gap, fpr_gap),
                "max_ece_gap": ece_gap,
                "max_brier_gap": brier_gap,
            }
        )
    return pd.DataFrame(records)
