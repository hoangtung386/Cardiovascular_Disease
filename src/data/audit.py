"""Phase P0 execution: EDA, data audit, threshold sensitivity, and split lock."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data.card import render_data_card
from src.data.loader import load_raw_dataset
from src.data.splitter import apply_holdout_split, create_locked_holdout_split
from src.data.variants import (
    CleanThresholds,
    apply_clean_variant,
    apply_raw_variant,
    compute_anomaly_breakdown,
)
from src.reporting.plots import plot_p0_eda_figures
from src.utils.io import load_yaml, save_dataframe_csv, save_json_with_provenance
from src.utils.logging import get_logger
from src.utils.seeding import set_global_seed

logger = get_logger(__name__)


def _compute_numeric_summary(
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


def _compute_sensitivity_table(
    df_raw: pd.DataFrame,
    thresholds_cfg: dict[str, Any],
) -> pd.DataFrame:
    """Compare row retention and target rate across RAW and CLEAN variants."""
    variants: list[CleanThresholds] = [
        CleanThresholds.from_dict(thresholds_cfg["clean_primary"]),
        *[
            CleanThresholds.from_dict(c)
            for c in thresholds_cfg.get("sensitivity_variants", [])
        ],
    ]

    records: list[dict[str, Any]] = [
        {
            "variant": "RAW",
            "description": "age->years, drop id, exact non-id deduplication only",
            "rows_kept": len(df_raw),
            "rows_removed_vs_raw": 0,
            "pct_removed_vs_raw": 0.0,
            "cardio_rate_kept": round(float(df_raw["cardio"].mean()), 4),
            "cardio_rate_removed": None,
        }
    ]

    for spec in variants:
        cleaned = apply_clean_variant(df_raw, thresholds=spec)
        kept_ids = set(cleaned["id"].tolist())
        removed = df_raw[~df_raw["id"].isin(kept_ids)]
        removed_rate = (
            round(float(removed["cardio"].mean()), 4) if len(removed) > 0 else None
        )
        n_removed = len(df_raw) - len(cleaned)
        records.append(
            {
                "variant": spec.name,
                "description": spec.description,
                "rows_kept": len(cleaned),
                "rows_removed_vs_raw": n_removed,
                "pct_removed_vs_raw": round(100.0 * n_removed / len(df_raw), 2),
                "cardio_rate_kept": round(float(cleaned["cardio"].mean()), 4),
                "cardio_rate_removed": removed_rate,
            }
        )
    return pd.DataFrame(records)


def run_p0_audit(
    *,
    base_config_path: str | Path = "configs/base.yaml",
    thresholds_config_path: str | Path = "configs/clean_thresholds.yaml",
    data_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute full Phase P0: EDA, data audit, split lock, figures, and Data Card."""
    base_cfg = load_yaml(base_config_path)
    thresholds_cfg = load_yaml(thresholds_config_path)
    seed = int(base_cfg["project"]["random_seed"])
    set_global_seed(seed)

    df_original = load_raw_dataset(
        data_path=data_path,
        delimiter=str(base_cfg["data"]["delimiter"]),
        expected_columns=base_cfg["data"]["expected_columns"],
    )

    df_raw = apply_raw_variant(df_original)
    primary_thresholds = CleanThresholds.from_dict(thresholds_cfg["clean_primary"])
    df_clean = apply_clean_variant(df_raw, thresholds=primary_thresholds)

    anomaly_summary = compute_anomaly_breakdown(df_original)
    sensitivity_df = _compute_sensitivity_table(df_raw, thresholds_cfg)
    numeric_summary_df = _compute_numeric_summary(df_raw, df_clean)

    manifest_path = Path(base_cfg["splits"]["manifest_path"])
    manifest = create_locked_holdout_split(
        df_raw,
        test_size=float(base_cfg["splits"]["test_size"]),
        seed=seed,
        manifest_path=manifest_path,
        config=base_cfg,
    )

    raw_dev, raw_test = apply_holdout_split(df_raw, manifest)
    clean_dev, clean_test = apply_holdout_split(df_clean, manifest)

    manifest_info = {
        "seed": seed,
        "raw_n_dev": len(raw_dev),
        "raw_n_test": len(raw_test),
        "raw_test_pct": 100.0 * len(raw_test) / len(df_raw),
        "raw_dev_rate": float(raw_dev["cardio"].mean()),
        "raw_test_rate": float(raw_test["cardio"].mean()),
        "clean_n_dev": len(clean_dev),
        "clean_n_test": len(clean_test),
        "clean_test_pct": 100.0 * len(clean_test) / len(df_clean),
        "clean_dev_rate": float(clean_dev["cardio"].mean()),
        "clean_test_rate": float(clean_test["cardio"].mean()),
    }

    corr_cols = [
        "ap_hi",
        "ap_lo",
        "age_years",
        "cholesterol",
        "weight",
        "gluc",
        "active",
        "smoke",
        "height",
        "alco",
        "gender",
    ]
    correlations = {
        col: round(float(df_clean[col].corr(df_clean["cardio"])), 4)
        for col in corr_cols
    }

    p0_dir = Path(base_cfg["outputs"]["p0_dir"])
    save_dataframe_csv(sensitivity_df, p0_dir / "threshold_sensitivity.csv")
    save_dataframe_csv(numeric_summary_df, p0_dir / "numeric_summary.csv")
    figures = plot_p0_eda_figures(
        df_clean,
        anomaly_summary,
        Path(base_cfg["outputs"]["figures_p0_dir"]),
    )

    audit_payload = {
        "anomaly_summary": anomaly_summary,
        "manifest_summary": manifest_info,
        "clean_correlations": correlations,
        "figures": figures,
    }
    save_json_with_provenance(
        audit_payload,
        p0_dir / "audit_summary.json",
        seed=seed,
        config={"base": base_cfg, "thresholds": thresholds_cfg},
    )

    render_data_card(
        anomaly_summary=anomaly_summary,
        sensitivity_df=sensitivity_df,
        numeric_summary_df=numeric_summary_df,
        manifest_info=manifest_info,
        correlations=correlations,
        output_path=Path(base_cfg["outputs"]["data_card_path"]),
    )

    logger.info("Phase P0 audit completed successfully. Outputs saved to %s", p0_dir)
    return audit_payload
