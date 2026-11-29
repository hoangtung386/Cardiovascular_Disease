"""Dataset variants (RAW, CLEAN, and sensitivity variants) with quantile support."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from src.core.config import CleanThresholds
from src.core.constants import DAYS_PER_YEAR, ID_COL

if TYPE_CHECKING:
    from src.core.types import VariantName

__all__ = [
    "CleanThresholds",
    "apply_clean_variant",
    "apply_conservative_bp_repair",
    "apply_raw_variant",
    "build_variant_dataframe",
    "get_clean_mask",
    "resolve_quantile_bounds",
]

_QUANTILE_COLUMNS: tuple[str, ...] = ("ap_hi", "ap_lo", "height", "weight")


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


def resolve_quantile_bounds(
    df_raw: pd.DataFrame,
    thresholds: CleanThresholds,
) -> dict[str, tuple[float, float]]:
    """Resolve quantile bounds once on the deduplicated RAW cohort."""
    bounds: dict[str, tuple[float, float]] = {}
    for column, low_q, high_q in thresholds.quantiles:
        if column not in df_raw.columns:
            raise ValueError(f"Cannot resolve quantile bound for missing {column!r}")
        low = float(df_raw[column].quantile(low_q))
        high = float(df_raw[column].quantile(high_q))
        bounds[column] = (low, high)
    return bounds


def _resolve_bounds(
    column: str,
    thresholds: CleanThresholds,
    quantile_bounds: dict[str, tuple[float, float]] | None,
) -> tuple[float, float]:
    if thresholds.mode == "quantile" and quantile_bounds and column in quantile_bounds:
        return quantile_bounds[column]
    absolute = {
        "ap_hi": (float(thresholds.ap_hi_min), float(thresholds.ap_hi_max)),
        "ap_lo": (float(thresholds.ap_lo_min), float(thresholds.ap_lo_max)),
        "height": (float(thresholds.height_min), float(thresholds.height_max)),
        "weight": (float(thresholds.weight_min), float(thresholds.weight_max)),
    }
    if column not in absolute:
        raise ValueError(f"Unsupported clean-threshold column: {column!r}")
    return absolute[column]


def get_clean_mask(
    df_raw: pd.DataFrame,
    thresholds: CleanThresholds,
    *,
    quantile_bounds: dict[str, tuple[float, float]] | None = None,
) -> pd.Series:
    """Return boolean mask of rows satisfying physiological plausibility bounds.

    ``mode="quantile"`` requires pre-resolved ``quantile_bounds`` so dev and test
    receive identical thresholds; otherwise the function raises.
    """
    if thresholds.mode == "quantile" and quantile_bounds is None:
        raise ValueError(
            "mode='quantile' requires quantile_bounds resolved once on the RAW cohort."
        )

    mask = pd.Series(True, index=df_raw.index)
    for column in _QUANTILE_COLUMNS:
        low, high = _resolve_bounds(column, thresholds, quantile_bounds)
        mask &= df_raw[column].between(low, high)

    if thresholds.require_ap_hi_gt_ap_lo:
        mask &= df_raw["ap_hi"] > df_raw["ap_lo"]
    if thresholds.min_pulse_pressure > 0:
        pulse = df_raw["ap_hi"] - df_raw["ap_lo"]
        mask &= pulse >= thresholds.min_pulse_pressure
    return mask


def apply_clean_variant(
    df_raw: pd.DataFrame,
    thresholds: CleanThresholds | None = None,
    *,
    quantile_bounds: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Create a CLEAN variant from an already-RAW-deduplicated DataFrame."""
    cfg = thresholds or CleanThresholds()
    if cfg.mode == "quantile" and quantile_bounds is None:
        quantile_bounds = resolve_quantile_bounds(df_raw, cfg)

    working = (
        apply_conservative_bp_repair(df_raw)
        if cfg.apply_conservative_repair
        else df_raw
    )
    mask = get_clean_mask(working, cfg, quantile_bounds=quantile_bounds)
    return working.loc[mask].reset_index(drop=True)


def _resolve_variant_spec(
    variant: str,
    thresholds: CleanThresholds | None,
    sensitivity_variants: dict[str, CleanThresholds] | None,
) -> CleanThresholds:
    if variant == "CLEAN":
        return thresholds or CleanThresholds()
    if sensitivity_variants and variant in sensitivity_variants:
        return sensitivity_variants[variant]
    raise ValueError(f"Unsupported dataset variant: {variant!r}")


def build_variant_dataframe(
    df_original: pd.DataFrame,
    variant: VariantName,
    *,
    thresholds: CleanThresholds | None = None,
    sensitivity_variants: dict[str, CleanThresholds] | None = None,
    quantile_bounds: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Build any configured dataset variant from the original CSV frame."""
    df_raw = apply_raw_variant(df_original)
    if variant == "RAW":
        return df_raw

    spec = _resolve_variant_spec(str(variant), thresholds, sensitivity_variants)
    if spec.mode == "quantile" and quantile_bounds is None:
        quantile_bounds = resolve_quantile_bounds(df_raw, spec)
    return apply_clean_variant(df_raw, thresholds=spec, quantile_bounds=quantile_bounds)
