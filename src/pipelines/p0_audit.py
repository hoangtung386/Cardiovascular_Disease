"""Phase P0 pipeline: EDA, data audit, threshold sensitivity, and split lock."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.core.config import load_benchmark_config
from src.core.constants import TARGET_COL
from src.core.io import save_dataframe_csv, save_json_with_provenance
from src.core.logging import get_logger
from src.core.seeding import set_global_seed
from src.data.audit import (
    compute_anomaly_breakdown,
    compute_numeric_summary,
    compute_sensitivity_table,
    compute_variant_summary,
)
from src.data.loader import load_raw_dataset
from src.data.splitter import apply_holdout_split, create_locked_holdout_split
from src.data.variants import (
    apply_clean_variant,
    apply_raw_variant,
    resolve_quantile_bounds,
)
from src.pipelines.common import assert_holdout_available
from src.reporting.data_card import render_data_card
from src.reporting.plots import (
    plot_p0_bp_outlier_distribution,
    plot_p0_eda_figures,
)

if TYPE_CHECKING:
    from src.core.config import BenchmarkConfig

logger = get_logger(__name__)

_CORR_COLUMNS: tuple[str, ...] = (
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
)


def run_p0_audit(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    base_config_path: str | Path | None = None,
    thresholds_config_path: str | Path | None = None,
    data_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute Phase P0: EDA, data audit, split lock, figures, and Data Card."""
    cfg = config or load_benchmark_config(
        config_dir=config_dir,
        base_path=base_config_path,
        thresholds_path=thresholds_config_path,
    )
    assert_holdout_available(cfg)
    seed = cfg.base.project.random_seed
    set_global_seed(seed)

    df_original = load_raw_dataset(data_path=data_path, data_config=cfg.base.data)
    df_raw = apply_raw_variant(df_original)
    df_clean = apply_clean_variant(df_raw, thresholds=cfg.thresholds.clean_primary)

    anomaly_summary = compute_anomaly_breakdown(
        df_original, thresholds=cfg.thresholds.clean_primary
    )
    sensitivity_df = compute_sensitivity_table(df_raw, cfg.thresholds)
    numeric_summary_df = compute_numeric_summary(df_raw, df_clean)

    variant_frames = {"RAW": df_raw, "CLEAN": df_clean}
    for spec in cfg.thresholds.sensitivity_variants:
        bounds = (
            resolve_quantile_bounds(df_raw, spec) if spec.mode == "quantile" else None
        )
        variant_frames[spec.name] = apply_clean_variant(
            df_raw, thresholds=spec, quantile_bounds=bounds
        )
    variant_summary_df = compute_variant_summary(df_raw, variant_frames)

    quantile_bounds = {
        spec.name: resolve_quantile_bounds(df_raw, spec)
        for spec in cfg.thresholds.sensitivity_variants
        if spec.mode == "quantile"
    }

    manifest = create_locked_holdout_split(
        df_raw,
        test_size=cfg.base.splits.test_size,
        seed=seed,
        manifest_path=cfg.base.splits.manifest_path,
        config=cfg.to_hashable_dict(),
    )

    raw_dev, raw_test = apply_holdout_split(df_raw, manifest)
    clean_dev, clean_test = apply_holdout_split(df_clean, manifest)

    manifest_info = {
        "seed": seed,
        "raw_n_dev": len(raw_dev),
        "raw_n_test": len(raw_test),
        "raw_test_pct": 100.0 * len(raw_test) / len(df_raw),
        "raw_dev_rate": float(raw_dev[TARGET_COL].mean()),
        "raw_test_rate": float(raw_test[TARGET_COL].mean()),
        "clean_n_dev": len(clean_dev),
        "clean_n_test": len(clean_test),
        "clean_test_pct": 100.0 * len(clean_test) / len(df_clean),
        "clean_dev_rate": float(clean_dev[TARGET_COL].mean()),
        "clean_test_rate": float(clean_test[TARGET_COL].mean()),
    }

    correlations = {
        col: round(float(df_clean[col].corr(df_clean[TARGET_COL])), 4)
        for col in _CORR_COLUMNS
    }

    p0_dir = Path(cfg.base.outputs.p0_dir)
    save_dataframe_csv(sensitivity_df, p0_dir / "threshold_sensitivity.csv")
    save_dataframe_csv(variant_summary_df, p0_dir / "variant_summary.csv")
    save_dataframe_csv(numeric_summary_df, p0_dir / "numeric_summary.csv")
    figures = plot_p0_eda_figures(
        df_clean,
        anomaly_summary,
        Path(cfg.base.outputs.figures_p0_dir),
        age_bins=cfg.base.subgroups.age_bins,
        age_labels=cfg.base.subgroups.age_labels,
    )
    figures.append(
        plot_p0_bp_outlier_distribution(df_raw, Path(cfg.base.outputs.figures_p0_dir))
    )

    audit_payload = {
        "anomaly_summary": anomaly_summary,
        "manifest_summary": manifest_info,
        "clean_correlations": correlations,
        "quantile_bounds": {
            name: {col: list(pair) for col, pair in bounds.items()}
            for name, bounds in quantile_bounds.items()
        },
        "figures": figures,
    }
    save_json_with_provenance(
        audit_payload,
        p0_dir / "audit_summary.json",
        seed=seed,
        config=cfg.to_hashable_dict(),
    )
    save_json_with_provenance(
        {
            "quantile_bounds": {
                name: {col: list(pair) for col, pair in bounds.items()}
                for name, bounds in quantile_bounds.items()
            }
        },
        p0_dir / "variant_bounds.json",
        seed=seed,
        config=cfg.to_hashable_dict(),
    )

    render_data_card(
        anomaly_summary=anomaly_summary,
        sensitivity_df=sensitivity_df,
        numeric_summary_df=numeric_summary_df,
        manifest_info=manifest_info,
        correlations=correlations,
        output_path=Path(cfg.base.outputs.data_card_path),
    )

    logger.info("Phase P0 audit completed. Outputs saved to %s", p0_dir)
    return audit_payload
