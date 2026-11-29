"""Dataset variants (RAW vs. CLEAN) and physiological anomaly auditing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from src.core.config import CleanThresholds, ThresholdsConfig
from src.core.constants import DAYS_PER_YEAR, ID_COL, TARGET_COL

if TYPE_CHECKING:
    from src.core.types import VariantName

__all__ = [
    "CleanThresholds",
    "apply_clean_variant",
    "apply_conservative_bp_repair",
    "apply_raw_variant",
    "build_variant_dataframe",
    "compute_anomaly_breakdown",
    "compute_numeric_summary",
    "compute_sensitivity_table",
    "get_clean_mask",
]


def apply_raw_variant(df: pd.DataFrame) -> pd.DataFrame:
    """Create the RAW variant: preserve id, convert age->years, drop exact dups."""
    out = df.copy()
    out["age_years"] = out["age"] / DAYS_PER_YEAR
    non_id_cols = [col for col in df.columns if col != ID_COL]
    return out.drop_duplicates(subset=non_id_cols, keep="first").reset_index(drop=True)


def apply_conservative_bp_repair(df: pd.DataFrame) -> pd.DataFrame:
    """Apply transparent typo repairs for sensitivity analysis only.

    Repairs only unambiguous scale errors (values >= 1000 divided by 10/100, values in
    [1, 25] multiplied by 10, negative sign flipped) and plausible systolic/diastolic
    swaps before plausibility filtering.
    """
    repaired = df.copy()

    for col in ("ap_hi", "ap_lo"):
        repaired[col] = repaired[col].abs()
        ge_10000 = repaired[col] >= 10000
        repaired.loc[ge_10000, col] = repaired.loc[ge_10000, col] // 100
        ge_1000 = (repaired[col] >= 1000) & (repaired[col] < 10000)
        repaired.loc[ge_1000, col] = repaired.loc[ge_1000, col] // 10
        div10 = (repaired[col] >= 1) & (repaired[col] <= 25)
        repaired.loc[div10, col] = repaired.loc[div10, col] * 10

    plausible_swap = (
        (repaired["ap_hi"] < repaired["ap_lo"])
        & repaired["ap_lo"].between(60, 250)
        & repaired["ap_hi"].between(30, 160)
    )
    hi_vals = repaired.loc[plausible_swap, "ap_lo"].copy()
    lo_vals = repaired.loc[plausible_swap, "ap_hi"].copy()
    repaired.loc[plausible_swap, "ap_hi"] = hi_vals
    repaired.loc[plausible_swap, "ap_lo"] = lo_vals
    return repaired


def get_clean_mask(df_raw: pd.DataFrame, thresholds: CleanThresholds) -> pd.Series:
    """Return boolean mask of rows satisfying physiological plausibility bounds."""
    mask = (
        df_raw["ap_hi"].between(thresholds.ap_hi_min, thresholds.ap_hi_max)
        & df_raw["ap_lo"].between(thresholds.ap_lo_min, thresholds.ap_lo_max)
        & df_raw["height"].between(thresholds.height_min, thresholds.height_max)
        & df_raw["weight"].between(thresholds.weight_min, thresholds.weight_max)
    )
    if thresholds.require_ap_hi_gt_ap_lo:
        mask = mask & (df_raw["ap_hi"] > df_raw["ap_lo"])
    if thresholds.min_pulse_pressure > 0:
        pulse = df_raw["ap_hi"] - df_raw["ap_lo"]
        mask = mask & (pulse >= thresholds.min_pulse_pressure)
    return mask


def apply_clean_variant(
    df_raw: pd.DataFrame,
    thresholds: CleanThresholds | None = None,
) -> pd.DataFrame:
    """Create a CLEAN variant from an already-RAW-deduplicated DataFrame."""
    cfg = thresholds or CleanThresholds()
    working = (
        apply_conservative_bp_repair(df_raw)
        if cfg.apply_conservative_repair
        else df_raw
    )
    mask = get_clean_mask(working, cfg)
    return working.loc[mask].reset_index(drop=True)


def build_variant_dataframe(
    df_original: pd.DataFrame,
    variant: VariantName,
    *,
    thresholds: CleanThresholds | None = None,
) -> pd.DataFrame:
    """Build either the ``RAW`` or ``CLEAN`` dataset variant consistently."""
    df_raw = apply_raw_variant(df_original)
    if variant == "RAW":
        return df_raw
    if variant == "CLEAN":
        return apply_clean_variant(df_raw, thresholds=thresholds)
    raise ValueError(f"Unsupported dataset variant: {variant!r}")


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
            s = frame[col]
            rows.append(
                {
                    "variant": variant_name,
                    "feature": col,
                    "count": len(s),
                    "mean": round(float(s.mean()), 3),
                    "std": round(float(s.std()), 3),
                    "min": round(float(s.min()), 3),
                    "p01": round(float(s.quantile(0.01)), 3),
                    "median": round(float(s.median()), 3),
                    "p99": round(float(s.quantile(0.99)), 3),
                    "max": round(float(s.max()), 3),
                }
            )
    return pd.DataFrame(rows)


def compute_sensitivity_table(
    df_raw: pd.DataFrame,
    thresholds_cfg: ThresholdsConfig,
) -> pd.DataFrame:
    """Compare row retention and target rate across RAW and CLEAN variants."""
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
        }
    ]

    for spec in variants:
        cleaned = apply_clean_variant(df_raw, thresholds=spec)
        kept_ids = set(cleaned[ID_COL].tolist())
        removed = df_raw[~df_raw[ID_COL].isin(kept_ids)]
        removed_rate = (
            round(float(removed[TARGET_COL].mean()), 4) if len(removed) > 0 else None
        )
        n_removed = len(df_raw) - len(cleaned)
        records.append(
            {
                "variant": spec.name,
                "description": spec.description,
                "rows_kept": len(cleaned),
                "rows_removed_vs_raw": n_removed,
                "pct_removed_vs_raw": round(100.0 * n_removed / len(df_raw), 2),
                "cardio_rate_kept": round(float(cleaned[TARGET_COL].mean()), 4),
                "cardio_rate_removed": removed_rate,
            }
        )
    return pd.DataFrame(records)
