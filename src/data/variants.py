"""Dataset variants (RAW vs. CLEAN) and physiological anomaly auditing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

DAYS_PER_YEAR: float = 365.25


@dataclass(frozen=True)
class CleanThresholds:
    """Physiological plausibility bounds defining a CLEAN dataset variant."""

    name: str = "CLEAN"
    description: str = "Strict physiological plausibility filter (pure exclusion)"
    ap_hi_min: int = 70
    ap_hi_max: int = 240
    ap_lo_min: int = 40
    ap_lo_max: int = 150
    require_ap_hi_gt_ap_lo: bool = True
    min_pulse_pressure: int = 10
    height_min: int = 120
    height_max: int = 220
    weight_min: float = 30.0
    weight_max: float = 200.0
    apply_conservative_repair: bool = False

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> CleanThresholds:
        """Instantiate CleanThresholds from a YAML dictionary."""
        return cls(
            name=str(cfg.get("name", "CLEAN")),
            description=str(cfg.get("description", "")),
            ap_hi_min=int(cfg.get("ap_hi_min", 70)),
            ap_hi_max=int(cfg.get("ap_hi_max", 240)),
            ap_lo_min=int(cfg.get("ap_lo_min", 40)),
            ap_lo_max=int(cfg.get("ap_lo_max", 150)),
            require_ap_hi_gt_ap_lo=bool(cfg.get("require_ap_hi_gt_ap_lo", True)),
            min_pulse_pressure=int(cfg.get("min_pulse_pressure", 10)),
            height_min=int(cfg.get("height_min", 120)),
            height_max=int(cfg.get("height_max", 220)),
            weight_min=float(cfg.get("weight_min", 30.0)),
            weight_max=float(cfg.get("weight_max", 200.0)),
            apply_conservative_repair=bool(cfg.get("apply_conservative_repair", False)),
        )


def apply_raw_variant(df: pd.DataFrame) -> pd.DataFrame:
    """Create the RAW variant: preserve id, convert age->years, drop exact dups."""
    out = df.copy()
    out["age_years"] = out["age"] / DAYS_PER_YEAR
    non_id_cols = [col for col in df.columns if col != "id"]
    return out.drop_duplicates(subset=non_id_cols, keep="first").reset_index(drop=True)


def apply_conservative_bp_repair(df: pd.DataFrame) -> pd.DataFrame:
    """Apply transparent typo repairs for sensitivity analysis only.

    Repairs only unambiguous scale errors (values >= 1000 divided by 10, values in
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


def compute_anomaly_breakdown(df_original: pd.DataFrame) -> dict[str, Any]:
    """Quantify duplicates, conflicting labels, and physiological anomalies."""
    feat_cols = [col for col in df_original.columns if col not in ("id", "cardio")]
    non_id_cols = [col for col in df_original.columns if col != "id"]

    exact_dups_all = int(df_original.duplicated().sum())
    exact_dups_no_id = int(df_original.duplicated(subset=non_id_cols).sum())
    feat_dups = int(df_original.duplicated(subset=feat_cols).sum())

    grouped = df_original.groupby(feat_cols, dropna=False)["cardio"].agg(
        ["count", "nunique"]
    )
    conflicts = grouped[grouped["nunique"] > 1]

    bp_lt = df_original[df_original["ap_hi"] < df_original["ap_lo"]]
    bp_lt_extra_zero = int((bp_lt["ap_lo"] >= 1000).sum())
    bp_lt_missing_zero = int(bp_lt["ap_hi"].between(1, 25).sum())
    bp_lt_negative = int(((bp_lt["ap_hi"] <= 0) | (bp_lt["ap_lo"] <= 0)).sum())
    bp_lt_plausible_swap = int(
        (bp_lt["ap_lo"].between(60, 250) & bp_lt["ap_hi"].between(30, 160)).sum()
    )

    bmi = df_original["weight"] / ((df_original["height"] / 100.0) ** 2)

    return {
        "n_rows_original": len(df_original),
        "exact_duplicates_with_id": exact_dups_all,
        "exact_duplicates_without_id": exact_dups_no_id,
        "feature_duplicates_without_id_or_target": feat_dups,
        "conflicting_label_feature_groups": len(conflicts),
        "conflicting_label_rows_involved": int(conflicts["count"].sum()),
        "ap_hi_le_zero": int((df_original["ap_hi"] <= 0).sum()),
        "ap_lo_le_zero": int((df_original["ap_lo"] <= 0).sum()),
        "ap_hi_lt_ap_lo_total": len(bp_lt),
        "ap_hi_lt_ap_lo_breakdown": {
            "ap_lo_ge_1000_extra_zero_typo": bp_lt_extra_zero,
            "ap_hi_1_to_25_missing_zero_typo": bp_lt_missing_zero,
            "negative_or_zero_bp": bp_lt_negative,
            "plausible_swapped_bp": bp_lt_plausible_swap,
        },
        "ap_hi_eq_ap_lo": int((df_original["ap_hi"] == df_original["ap_lo"]).sum()),
        "ap_hi_outside_70_240": int((~df_original["ap_hi"].between(70, 240)).sum()),
        "ap_lo_outside_40_150": int((~df_original["ap_lo"].between(40, 150)).sum()),
        "height_outside_120_220": int((~df_original["height"].between(120, 220)).sum()),
        "weight_outside_30_200": int(
            (~df_original["weight"].between(30.0, 200.0)).sum()
        ),
        "bmi_outside_12_60": int((~bmi.between(12.0, 60.0)).sum()),
    }
