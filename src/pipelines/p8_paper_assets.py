"""Phase P8 pipeline: Final locked 15% holdout evaluation, LaTeX tables & Model Card."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.core.config import load_benchmark_config
from src.core.constants import TARGET_COL
from src.core.io import save_json_with_provenance
from src.core.logging import get_logger
from src.core.seeding import set_global_seed
from src.core.types import to_binary_prob_matrix
from src.data.splitter import split_train_calibration_grouped
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.subgroups import assign_subgroup_labels, encode_group_pair
from src.models.registry import (
    build_model_pipeline,
    build_monotonic_gbdt,
    fit_and_predict_timed,
    transformed_feature_names,
)
from src.pipelines.common import load_dev_and_locked_test
from src.reporting.model_card import render_model_card
from src.reporting.tables import save_paper_table
from src.uncertainty.calibration import build_calibrator
from src.uncertainty.mondrian import mondrian_conformal

if TYPE_CHECKING:
    from src.core.config import BenchmarkConfig

logger = get_logger(__name__)


def _export_upstream_latex_tables(cfg: BenchmarkConfig, p8_dir: Path) -> list[str]:
    """Export LaTeX tables from existing P1/P2/P3/P5 artifacts when available."""
    exported: list[str] = []
    candidates = (
        (
            Path(cfg.base.outputs.p1_dir) / "p1_summary_metrics.csv",
            "table_p1_baselines",
            "Phase P1 repeated 5x5 CV baseline metrics.",
            "tab:p1_baselines",
        ),
        (
            Path(cfg.base.outputs.p2_dir) / "pitfall_inflation.csv",
            "table_p2_pitfalls",
            "Phase P2 metric distortion under common leakage pitfalls.",
            "tab:p2_pitfalls",
        ),
        (
            Path(cfg.base.outputs.p3_dir) / "p3_calibration_summary.csv",
            "table_p3_calibration",
            "Phase P3 post-hoc probability calibration summary.",
            "tab:p3_calibration",
        ),
        (
            Path(cfg.base.outputs.p5_dir) / "p5_ablation_summary.csv",
            "table_p5_ablations",
            "Phase P5 C3 ablation summary.",
            "tab:p5_ablations",
        ),
    )
    for src_csv, stem, caption, label in candidates:
        if src_csv.is_file():
            df = pd.read_csv(src_csv)
            _, tex_path = save_paper_table(
                df,
                csv_path=p8_dir / f"{stem}.csv",
                tex_path=p8_dir / f"{stem}.tex",
                caption=caption,
                label=label,
            )
            exported.append(str(tex_path))
    return exported


def run_p8_paper_assets(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate once on the locked 15% holdout test set and build paper assets."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    seed = cfg.base.project.random_seed
    set_global_seed(seed)

    dev_df, test_df = load_dev_and_locked_test(cfg, "CLEAN", data_path=data_path)
    fit_df, cal_df = split_train_calibration_grouped(
        dev_df, cal_fraction=cfg.base.splits.cal_fraction_within_train, seed=seed
    )

    y_fit = fit_df[TARGET_COL].to_numpy(dtype=np.int64)
    y_cal = cal_df[TARGET_COL].to_numpy(dtype=np.int64)
    y_test = test_df[TARGET_COL].to_numpy(dtype=np.int64)

    tree_names = transformed_feature_names(
        "engineered", fit_df.iloc[:10], model_family="tree"
    )

    base_pipe = build_model_pipeline("lightgbm", "engineered", seed=seed)
    p_base_test, tr_base, inf_base = fit_and_predict_timed(
        base_pipe, fit_df, y_fit, test_df
    )

    mono_pipe = build_monotonic_gbdt(
        tree_names,
        increasing=cfg.c3.monotonic_constraints.increasing,
        decreasing=cfg.c3.monotonic_constraints.decreasing,
        feature_set="engineered",
        seed=seed,
    )
    p_mono_test, tr_mono, inf_mono = fit_and_predict_timed(
        mono_pipe, fit_df, y_fit, test_df
    )
    p_mono_cal = mono_pipe.predict_proba(cal_df)[:, 1]

    calibrator = build_calibrator("platt").fit(y_cal, p_mono_cal)
    p_cal_cal = calibrator.predict_proba(p_mono_cal)
    p_cal_test = calibrator.predict_proba(p_mono_test)

    holdout_rows: list[dict[str, Any]] = []
    for label, probs, tr_t, inf_t in (
        ("lightgbm_uncalibrated", p_base_test, tr_base, inf_base),
        ("monotonic_lgbm_uncalibrated", p_mono_test, tr_mono, inf_mono),
        ("monotonic_lgbm_platt", p_cal_test, tr_mono, inf_mono),
    ):
        m = compute_classification_metrics(
            y_test,
            probs,
            n_bins=cfg.calibration.ece_n_bins,
            ece_strategy=cfg.calibration.ece_strategy,
        )
        holdout_rows.append(
            {"model": label, "train_time_s": tr_t, "infer_time_s": inf_t, **m}
        )
    holdout_df = pd.DataFrame(holdout_rows)

    # Mondrian conformal evaluation at 90% coverage across age_band on final_test.
    sub_cal = assign_subgroup_labels(cal_df, subgroup_config=cfg.base.subgroups)
    sub_test = assign_subgroup_labels(test_df, subgroup_config=cfg.base.subgroups)
    cal_codes, test_codes, _ = encode_group_pair(
        sub_cal["age_band"], sub_test["age_band"]
    )
    mon_res = mondrian_conformal(
        y_cal=y_cal,
        y_prob_cal=to_binary_prob_matrix(p_cal_cal),
        groups_cal=cal_codes,
        y_test=y_test,
        y_prob_test=to_binary_prob_matrix(p_cal_test),
        groups_test=test_codes,
        method="LAC",
        alpha=0.10,
        seed=seed,
    )

    auc_base = float(holdout_rows[0]["auc"])
    auc_mono_cal = float(holdout_rows[2]["auc"])
    cal_ece = float(holdout_rows[2]["ece"])
    cov_gap_pp = float(mon_res["coverage_gap"]) * 100.0
    hypotheses = {
        "c3_auc_gap_vs_best": abs(auc_base - auc_mono_cal),
        "auc_within_0_005": abs(auc_base - auc_mono_cal) <= 0.005,
        "calibrated_ece": cal_ece,
        "ece_lt_0_02": cal_ece < cfg.calibration.target_ece_threshold,
        "mondrian_coverage_gap_pp": cov_gap_pp,
        "coverage_gap_lt_2pp": (
            cov_gap_pp < cfg.conformal.group_coverage_gap_target_pp
        ),
        "mondrian_marginal_coverage_at_90": float(mon_res["metrics"]["coverage"]),
        "mondrian_mean_set_size_at_90": float(mon_res["metrics"]["mean_set_size"]),
    }

    p8_dir = Path(cfg.base.outputs.p8_dir)
    _, holdout_tex = save_paper_table(
        holdout_df,
        csv_path=p8_dir / "table_p8_final_holdout.csv",
        tex_path=p8_dir / "table_p8_final_holdout.tex",
        caption="Final once-only locked 15% holdout test evaluation (CLEAN cohort).",
        label="tab:p8_holdout",
    )
    exported_tables = [str(holdout_tex), *_export_upstream_latex_tables(cfg, p8_dir)]

    shap_csv = Path(cfg.base.outputs.p7_dir) / "p7_shap_global_importance.csv"
    shap_df = pd.read_csv(shap_csv) if shap_csv.is_file() else None
    render_model_card(
        holdout_df=holdout_df,
        hypotheses=hypotheses,
        shap_summary_df=shap_df,
        output_path=Path(cfg.base.outputs.model_card_path),
    )

    payload = {
        "n_test_rows": len(test_df),
        "holdout_metrics": holdout_rows,
        "stretch_hypotheses": hypotheses,
        "latex_tables": exported_tables,
        "model_card_path": str(cfg.base.outputs.model_card_path),
    }
    save_json_with_provenance(
        payload,
        p8_dir / "p8_holdout_summary.json",
        seed=seed,
        config=cfg.to_hashable_dict(),
    )
    logger.info("Phase P8 paper assets & Model Card saved to %s", p8_dir)
    return payload
