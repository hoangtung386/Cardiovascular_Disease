"""Dataset audit, variant summaries, and threshold sensitivity tables."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.core.config import CleanThresholds, ThresholdsConfig
from src.core.constants import ID_COL, TARGET_COL
from src.data.variants import (
    apply_clean_variant,
    resolve_quantile_bounds,
)

__all__ = [
    "compute_anomaly_breakdown",
    "compute_numeric_summary",
    "compute_sensitivity_table",
    "compute_variant_summary",
]


def _hypotension_rate(frame: pd.DataFrame) -> float:
    if frame.empty:
        return 0.0
    flag = (frame["ap_hi"] < 90) | (frame["ap_lo"] < 60)
    return round(float(flag.mean()), 4)


def compute_anomaly_breakdown(
    df_original: pd.DataFrame,
    thresholds: CleanThresholds | None = None,
) -> dict[str, Any]:
    """Quantify duplicates, conflicting labels, and physiological anomalies."""
    cfg = thresholds or CleanThresholds()
    feat_cols = [col for col in df_original.columns if col not in (ID_COL, TARGET_COL)]
    non_id_cols = [col for col in df_original.columns if col != ID_COL]

    n_total = len(df_original)
    n_positive = int((df_original[TARGET_COL] == 1).sum())
    n_negative = n_total - n_positive
    n_nulls = int(df_original.isna().sum().sum())

    exact_dups_all = int(df_original.duplicated().sum())
    exact_dups_no_id = int(df_original.duplicated(subset=non_id_cols).sum())
    feat_dups = int(df_original.duplicated(subset=feat_cols).sum())

    grouped = df_original.groupby(feat_cols, dropna=False)[TARGET_COL].agg(
        ["count", "nunique"]
    )
    conflicts = grouped[grouped["nunique"] > 1]

    bp_lt = df_original[df_original["ap_hi"] < df_original["ap_lo"]]
    neg_mask = (bp_lt["ap_hi"] <= 0) | (bp_lt["ap_lo"] <= 0)
    extra_zero_mask = (~neg_mask) & (bp_lt["ap_lo"] >= 1000)
    missing_zero_mask = (~neg_mask) & (~extra_zero_mask) & bp_lt["ap_hi"].between(1, 25)
    swap_mask = (
        (~neg_mask)
        & (~extra_zero_mask)
        & (~missing_zero_mask)
        & bp_lt["ap_lo"].between(60, 250)
        & bp_lt["ap_hi"].between(30, 160)
    )
    other_mask = ~(neg_mask | extra_zero_mask | missing_zero_mask | swap_mask)

    bmi = df_original["weight"] / ((df_original["height"] / 100.0) ** 2)

    return {
        "n_rows_original": n_total,
        "n_cols_original": int(df_original.shape[1]),
        "n_nulls_original": n_nulls,
        "hypotension_rate_raw": _hypotension_rate(df_original),
        "target_balance": {
            "n_negative": n_negative,
            "n_positive": n_positive,
            "negative_pct": round(100.0 * n_negative / max(n_total, 1), 2),
            "positive_pct": round(100.0 * n_positive / max(n_total, 1), 2),
        },
        "exact_duplicates_with_id": exact_dups_all,
        "exact_duplicates_without_id": exact_dups_no_id,
        "feature_duplicates_without_id_or_target": feat_dups,
        "conflicting_label_feature_groups": len(conflicts),
        "conflicting_label_rows_involved": int(conflicts["count"].sum()),
        "ap_hi_le_zero": int((df_original["ap_hi"] <= 0).sum()),
        "ap_lo_le_zero": int((df_original["ap_lo"] <= 0).sum()),
        "ap_hi_lt_ap_lo_total": len(bp_lt),
        "ap_hi_lt_ap_lo_breakdown": {
            "ap_lo_ge_1000_extra_zero_typo": int(extra_zero_mask.sum()),
            "ap_hi_1_to_25_missing_zero_typo": int(missing_zero_mask.sum()),
            "negative_or_zero_bp": int(neg_mask.sum()),
            "plausible_swapped_bp": int(swap_mask.sum()),
            "other_ap_hi_lt_ap_lo": int(other_mask.sum()),
        },
        "ap_hi_eq_ap_lo": int((df_original["ap_hi"] == df_original["ap_lo"]).sum()),
        "thresholds_used": {
            "ap_hi": [cfg.ap_hi_min, cfg.ap_hi_max],
            "ap_lo": [cfg.ap_lo_min, cfg.ap_lo_max],
            "height": [cfg.height_min, cfg.height_max],
            "weight": [cfg.weight_min, cfg.weight_max],
        },
        "ap_hi_outside_bounds": int(
            (~df_original["ap_hi"].between(cfg.ap_hi_min, cfg.ap_hi_max)).sum()
        ),
        "ap_lo_outside_bounds": int(
            (~df_original["ap_lo"].between(cfg.ap_lo_min, cfg.ap_lo_max)).sum()
        ),
        "height_outside_bounds": int(
            (~df_original["height"].between(cfg.height_min, cfg.height_max)).sum()
        ),
        "weight_outside_bounds": int(
            (~df_original["weight"].between(cfg.weight_min, cfg.weight_max)).sum()
        ),
        "bmi_outside_12_60": int((~bmi.between(12.0, 60.0)).sum()),
    }


def compute_numeric_summary(
    df_raw: pd.DataFrame, df_clean: pd.DataFrame
) -> pd.DataFrame:
    """Compute descriptive statistics for RAW vs. CLEAN numeric attributes."""
    cols = ["age_years", "height", "weight", "ap_hi", "ap_lo"]
    rows: list[dict[str, Any]] = []
    for variant_name, frame in (("RAW", df_raw), ("CLEAN", df_clean)):
        for col in cols:
            series = frame[col]
            rows.append(
                {
                    "variant": variant_name,
                    "feature": col,
                    "count": len(series),
                    "mean": round(float(series.mean()), 3),
                    "std": round(float(series.std()), 3),
                    "min": round(float(series.min()), 3),
                    "p01": round(float(series.quantile(0.01)), 3),
                    "median": round(float(series.median()), 3),
                    "p99": round(float(series.quantile(0.99)), 3),
                    "max": round(float(series.max()), 3),
                }
            )
    return pd.DataFrame(rows)


def compute_sensitivity_table(
    df_raw: pd.DataFrame,
    thresholds_cfg: ThresholdsConfig,
) -> pd.DataFrame:
    """Compare row retention, target rate, and hypotension rate across variants."""
    variants: list[CleanThresholds] = [
        thresholds_cfg.clean_primary,
        *thresholds_cfg.sensitivity_variants,
    ]

    records: list[dict[str, Any]] = [
        {
            "variant": "RAW",
            "description": "age->years, drop id, exact non-id deduplication only",
            "rows_kept": len(df_raw),
            "rows_removed_vs_raw": 0,
            "pct_removed_vs_raw": 0.0,
            "cardio_rate_kept": round(float(df_raw[TARGET_COL].mean()), 4),
            "cardio_rate_removed": None,
            "hypotension_rate_kept": _hypotension_rate(df_raw),
            "target_balance_delta_pp": 0.0,
        }
    ]

    base_rate = float(df_raw[TARGET_COL].mean())
    for spec in variants:
        bounds = (
            resolve_quantile_bounds(df_raw, spec) if spec.mode == "quantile" else None
        )
        cleaned = apply_clean_variant(df_raw, thresholds=spec, quantile_bounds=bounds)
        kept_ids = set(cleaned[ID_COL].tolist())
        removed = df_raw[~df_raw[ID_COL].isin(kept_ids)]
        removed_rate = (
            round(float(removed[TARGET_COL].mean()), 4) if len(removed) > 0 else None
        )
        n_removed = len(df_raw) - len(cleaned)
        kept_rate = float(cleaned[TARGET_COL].mean())
        records.append(
            {
                "variant": spec.name,
                "description": spec.description,
                "rows_kept": len(cleaned),
                "rows_removed_vs_raw": n_removed,
                "pct_removed_vs_raw": round(100.0 * n_removed / len(df_raw), 2),
                "cardio_rate_kept": round(kept_rate, 4),
                "cardio_rate_removed": removed_rate,
                "hypotension_rate_kept": _hypotension_rate(cleaned),
                "target_balance_delta_pp": round(100.0 * (kept_rate - base_rate), 2),
            }
        )
    return pd.DataFrame(records)


def compute_variant_summary(
    df_original: pd.DataFrame,
    variants: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """One row per variant: n_rows, removed, removed_pct, target_rate, delta_pp."""
    base_rate = float(df_original[TARGET_COL].mean())
    rows: list[dict[str, Any]] = []
    for name, frame in variants.items():
        rate = float(frame[TARGET_COL].mean())
        rows.append(
            {
                "variant": name,
                "n_rows": len(frame),
                "n_removed": len(df_original) - len(frame),
                "removed_pct": round(100 * (1 - len(frame) / len(df_original)), 2),
                "target_rate": round(rate, 4),
                "target_balance_delta_pp": round(100 * (rate - base_rate), 2),
            }
        )
    return pd.DataFrame(rows)
