"""Phase P8 pipeline: one-shot locked holdout evaluation and paper assets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from src.core.config import load_benchmark_config
from src.core.constants import TARGET_COL
from src.core.io import get_git_hash, save_dataframe_csv, save_json_with_provenance
from src.core.logging import get_logger
from src.core.seeding import set_global_seed
from src.core.types import to_binary_prob_matrix
from src.data.loader import resolve_data_path
from src.data.splitter import load_split_manifest, verify_manifest_hashes
from src.evaluation.clinical_utility import decision_curve
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.subgroups import (
    assign_subgroup_labels,
    compute_subgroup_metrics,
)
from src.models.registry import fit_and_predict_timed
from src.pipelines.common import (
    assert_cal_conf_disjoint,
    assert_holdout_available,
    load_dev_and_locked_test,
    split_fit_cal_conf,
)
from src.pipelines.p8_helpers import (
    bootstrap_ci_block,
    build_candidate_pipeline,
    conformal_rows,
    copy_paper_assets,
    export_upstream_latex_tables,
    load_p1_tuned_params,
    max_coverage_gap_pp,
    pairwise_tests,
    select_candidates,
    validate_p8_prerequisites,
)
from src.reporting.manifest import build_run_manifest
from src.reporting.model_card import render_model_card
from src.reporting.tables import save_paper_table
from src.uncertainty.calibration import build_calibrator

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.core.config import BenchmarkConfig
    from src.core.types import FeatureSetType, VariantName

logger = get_logger(__name__)


def run_p8_paper_assets(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
    candidates: Sequence[str] | None = None,
    confirm_holdout: bool = False,
    n_bootstrap: int = 10_000,
) -> dict[str, Any]:
    """Evaluate once on the locked 15% holdout and build paper assets.

    The holdout is a one-shot resource: this function refuses to run without
    ``confirm_holdout=True`` and verifies the manifest fingerprint before predicting.
    """
    if not confirm_holdout:
        raise RuntimeError(
            "Holdout evaluation requires --confirm-holdout; "
            "this is a one-shot resource."
        )
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}.")

    cfg = config or load_benchmark_config(config_dir=config_dir)
    assert_holdout_available(cfg)
    completed_phases = validate_p8_prerequisites(cfg)
    seed = cfg.base.project.random_seed
    set_global_seed(seed)
    manifest = load_split_manifest(cfg.base.splits.manifest_path)
    selected = select_candidates(cfg, candidates)
    tuned_params = load_p1_tuned_params(cfg)
    if not selected:
        raise ValueError("P8 requires at least one candidate model.")

    allowed_variants = {
        "RAW",
        "CLEAN",
        *(spec.name for spec in cfg.thresholds.sensitivity_variants),
    }
    enabled_models = set(cfg.models.all_enabled_estimator_names())
    candidate_keys: set[tuple[str, str, str]] = set()
    candidate_pipelines: dict[tuple[str, str, str], Any] = {}
    for candidate in selected:
        variant = candidate["variant"]
        feature_set = candidate["feature_set"]
        model_name = candidate["model"]
        key = (variant, feature_set, model_name)
        if key in candidate_keys:
            raise ValueError(f"Duplicate P8 candidate: {key}")
        candidate_keys.add(key)
        if variant not in allowed_variants:
            raise ValueError(f"Unsupported P8 dataset variant: {variant!r}")
        if feature_set not in cfg.models.feature_sets:
            raise ValueError(f"Unsupported P8 feature set: {feature_set!r}")
        if model_name not in enabled_models:
            raise ValueError(f"Unknown or disabled P8 model: {model_name!r}")
        candidate_pipelines[key] = build_candidate_pipeline(
            cfg,
            model_name,
            cast("FeatureSetType", feature_set),
            seed=seed,
            variant=variant,
            tuned_params=tuned_params,
        )

    resolve_data_path(
        explicit_path=data_path,
        candidate_paths=cfg.base.data.candidate_paths,
        kaggle_glob=cfg.base.data.kaggle_glob,
    )
    p8_dir = Path(cfg.base.outputs.p8_dir)
    p8_dir.mkdir(parents=True, exist_ok=True)
    holdout_lock = p8_dir / ".holdout_started"
    try:
        with holdout_lock.open("x", encoding="utf-8") as handle:
            json.dump(
                {
                    "status": "started",
                    "git_hash": get_git_hash(),
                    "candidates": selected,
                },
                handle,
                indent=2,
            )
    except FileExistsError as exc:
        raise RuntimeError(
            f"The locked holdout has already been consumed or a P8 run started: "
            f"{holdout_lock}"
        ) from exc

    raw_dev, raw_test = load_dev_and_locked_test(cfg, "RAW", data_path=data_path)
    verify_manifest_hashes(raw_dev, raw_test, manifest)

    dev_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    holdout_rows: list[dict[str, Any]] = []
    conformal_rows_all: list[dict[str, Any]] = []
    subgroup_frames: list[pd.DataFrame] = []
    dca_frames: list[pd.DataFrame] = []
    prediction_cache: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] = {}

    for candidate in selected:
        variant = cast("VariantName", candidate["variant"])
        feature_set = cast("FeatureSetType", candidate["feature_set"])
        model_name = candidate["model"]
        if variant not in dev_cache:
            dev_cache[variant] = load_dev_and_locked_test(
                cfg, variant, data_path=data_path
            )
        dev_df, test_df = dev_cache[variant]

        fit_df, cal_df, conf_df = split_fit_cal_conf(dev_df, cfg, seed=seed)
        assert_cal_conf_disjoint(
            cal_df,
            conf_df,
            enabled=cfg.base.project.strict_validity_checks,
        )
        y_fit = fit_df[TARGET_COL].to_numpy(dtype=np.int64)
        y_cal = cal_df[TARGET_COL].to_numpy(dtype=np.int64)
        y_conf = conf_df[TARGET_COL].to_numpy(dtype=np.int64)
        y_test = test_df[TARGET_COL].to_numpy(dtype=np.int64)

        pipeline = candidate_pipelines[(variant, feature_set, model_name)]
        prob_test_raw, train_time, infer_time = fit_and_predict_timed(
            pipeline, fit_df, y_fit, test_df
        )
        calibrator = build_calibrator("platt").fit(
            y_cal, pipeline.predict_proba(cal_df)[:, 1]
        )
        prob_test = calibrator.predict_proba(prob_test_raw)
        prob_conf = to_binary_prob_matrix(
            calibrator.predict_proba(pipeline.predict_proba(conf_df)[:, 1])
        )
        prob_test_mat = to_binary_prob_matrix(prob_test)

        metrics = compute_classification_metrics(
            y_test,
            prob_test,
            n_bins=cfg.calibration.ece_n_bins,
            ece_strategy=cfg.calibration.ece_strategy,
        )
        holdout_rows.append(
            {
                "variant": variant,
                "feature_set": feature_set,
                "model": model_name,
                "calibrator": "platt",
                "train_time_s": train_time,
                "infer_time_s": infer_time,
                **metrics,
                **bootstrap_ci_block(y_test, prob_test, cfg, n_bootstrap=n_bootstrap),
            }
        )
        prediction_cache[(variant, feature_set, model_name)] = (y_test, prob_test)

        for axis in cfg.base.subgroups.group_columns:
            conformal_rows_all.extend(
                conformal_rows(
                    cfg,
                    variant=variant,
                    feature_set=feature_set,
                    model_name=model_name,
                    axis=axis,
                    y_conf=y_conf,
                    prob_conf=prob_conf,
                    y_test=y_test,
                    prob_test=prob_test_mat,
                    conf_df=conf_df,
                    test_df=test_df,
                )
            )

        sub_test = assign_subgroup_labels(test_df, subgroup_config=cfg.base.subgroups)
        subgroup_metrics = compute_subgroup_metrics(
            y_test,
            prob_test,
            sub_test,
            group_columns=cfg.base.subgroups.group_columns,
            n_bins=cfg.calibration.ece_n_bins,
            ece_strategy=cfg.calibration.ece_strategy,
        )
        subgroup_metrics["variant"] = variant
        subgroup_metrics["feature_set"] = feature_set
        subgroup_metrics["model"] = model_name
        subgroup_frames.append(subgroup_metrics)

        dca = decision_curve(y_test, prob_test)
        dca["variant"] = variant
        dca["feature_set"] = feature_set
        dca["model"] = model_name
        dca_frames.append(dca)

    holdout_df = pd.DataFrame(holdout_rows)
    conformal_df = pd.DataFrame(conformal_rows_all)
    subgroup_df = pd.concat(subgroup_frames, ignore_index=True)
    dca_df = pd.concat(dca_frames, ignore_index=True)
    pairwise_df = pairwise_tests(prediction_cache)
    calibration_df = _calibration_subset(holdout_df)

    _save_p8_frames(
        p8_dir,
        holdout_df=holdout_df,
        calibration_df=calibration_df,
        conformal_df=conformal_df,
        subgroup_df=subgroup_df,
        pairwise_df=pairwise_df,
        dca_df=dca_df,
        candidates=selected,
    )
    exported_tables = _save_p8_tables(
        p8_dir,
        holdout_df=holdout_df,
        calibration_df=calibration_df,
        conformal_df=conformal_df,
        subgroup_df=subgroup_df,
    )
    exported_tables.extend(export_upstream_latex_tables(cfg, p8_dir))

    hypotheses = _stretch_hypotheses(cfg, holdout_rows, conformal_df)
    shap_csv = Path(cfg.base.outputs.p7_dir) / "p7_shap_global_importance.csv"
    shap_df = pd.read_csv(shap_csv) if shap_csv.is_file() else None
    render_model_card(
        holdout_df=holdout_df,
        hypotheses=hypotheses,
        shap_summary_df=shap_df,
        conformal_df=conformal_df,
        subgroup_df=subgroup_df,
        dca_df=dca_df,
        calibration_df=calibration_df,
        output_path=Path(cfg.base.outputs.model_card_path),
    )

    paper_assets = copy_paper_assets(cfg, p8_dir)
    manifest_path = Path(cfg.base.outputs.p0_dir).parent / "manifest.json"
    payload = {
        "n_test_rows": len(next(iter(dev_cache.values()))[1]),
        "candidates": selected,
        "holdout_metrics": holdout_rows,
        "stretch_hypotheses": hypotheses,
        "pairwise_tests": pairwise_df.to_dict(orient="records"),
        "latex_tables": exported_tables,
        "paper_assets": paper_assets,
        "manifest_path": str(manifest_path),
        "model_card_path": str(cfg.base.outputs.model_card_path),
    }
    save_json_with_provenance(
        payload,
        p8_dir / "p8_holdout_summary.json",
        seed=seed,
        config=cfg.to_hashable_dict(),
    )

    run_manifest = build_run_manifest(
        cfg, data_path=data_path, phases=[*completed_phases, "p8"]
    )
    manifest_path.write_text(
        json.dumps(run_manifest, indent=2, default=str), encoding="utf-8"
    )
    holdout_lock.write_text(
        json.dumps(
            {
                "status": "completed",
                "git_hash": run_manifest["git_hash"],
                "candidates": selected,
                "summary": str(p8_dir / "p8_holdout_summary.json"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Phase P8 paper assets & Model Card saved to %s", p8_dir)
    return payload


def _calibration_subset(holdout_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        column
        for column in (
            "variant",
            "feature_set",
            "model",
            "calibrator",
            "auc",
            "auc_ci_low",
            "auc_ci_high",
            "brier",
            "brier_ci_low",
            "brier_ci_high",
            "log_loss",
            "ece",
            "ece_ci_low",
            "ece_ci_high",
            "mce",
            "calibration_slope",
            "calibration_intercept",
        )
        if column in holdout_df.columns
    ]
    return holdout_df[columns].copy()


def _save_p8_frames(
    p8_dir: Path,
    *,
    holdout_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    conformal_df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    dca_df: pd.DataFrame,
    candidates: list[dict[str, str]],
) -> None:
    save_dataframe_csv(holdout_df, p8_dir / "p8_main_results.csv")
    save_dataframe_csv(calibration_df, p8_dir / "p8_calibration_holdout.csv")
    save_dataframe_csv(conformal_df, p8_dir / "p8_conformal_holdout.csv")
    save_dataframe_csv(subgroup_df, p8_dir / "p8_subgroup_results.csv")
    save_dataframe_csv(pairwise_df, p8_dir / "p8_pairwise_tests.csv")
    save_dataframe_csv(dca_df, p8_dir / "p8_dca.csv")
    (p8_dir / "p8_candidates.json").write_text(
        json.dumps(candidates, indent=2), encoding="utf-8"
    )


def _save_p8_tables(
    p8_dir: Path,
    *,
    holdout_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    conformal_df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
) -> list[str]:
    exported: list[str] = []
    for frame, stem, caption, label in (
        (
            holdout_df,
            "table2_main_results",
            "Final once-only locked 15% holdout evaluation with bootstrap CIs.",
            "tab:main_results",
        ),
        (
            calibration_df,
            "table3_calibration",
            "Holdout post-hoc calibration metrics.",
            "tab:calibration",
        ),
        (
            conformal_df,
            "table4_conformal",
            "Holdout conformal coverage and set size (marginal and Mondrian).",
            "tab:conformal",
        ),
        (
            subgroup_df,
            "table5_subgroups",
            "Holdout subgroup discrimination, calibration, and error rates.",
            "tab:subgroups",
        ),
        (
            holdout_df,
            "table_p8_final_holdout",
            "Final once-only locked 15% holdout evaluation (compatibility alias).",
            "tab:p8_holdout",
        ),
    ):
        _, tex_path = save_paper_table(
            frame,
            csv_path=p8_dir / f"{stem}.csv",
            tex_path=p8_dir / f"{stem}.tex",
            caption=caption,
            label=label,
        )
        exported.append(str(tex_path))
    return exported


def _stretch_hypotheses(
    cfg: BenchmarkConfig,
    holdout_rows: list[dict[str, Any]],
    conformal_df: pd.DataFrame,
) -> dict[str, Any]:
    best = max(holdout_rows, key=lambda row: row["auc"])
    gap_pp = max_coverage_gap_pp(conformal_df)
    return {
        "best_candidate_auc": float(best["auc"]),
        "calibrated_ece": float(best["ece"]),
        "ece_lt_0_02": float(best["ece"]) < cfg.calibration.target_ece_threshold,
        "mondrian_coverage_gap_pp": gap_pp,
        "coverage_gap_lt_2pp": gap_pp < cfg.conformal.group_coverage_gap_target_pp,
    }
