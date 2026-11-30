"""Phase P2 pipeline: factorial audit of metric inflation from common pitfalls."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.core.config import load_benchmark_config
from src.core.constants import TARGET_COL
from src.core.io import save_dataframe_csv, save_json_with_provenance
from src.core.logging import get_logger
from src.core.seeding import set_global_seed
from src.core.types import to_positive_probs
from src.data.loader import load_raw_dataset
from src.data.splitter import (
    apply_holdout_split,
    compute_feature_hashes,
    generate_grouped_cv_folds,
    load_split_manifest,
)
from src.data.variants import apply_raw_variant, build_variant_dataframe
from src.evaluation.metrics import compute_classification_metrics
from src.features.engineering import ClinicalFeatureEngineer
from src.models.registry import build_estimator, build_model_pipeline
from src.pipelines.common import variant_threshold_map
from src.pipelines.p2_helpers import (
    ARMS,
    PitfallArm,
    eval_matrix_folds,
    eval_pipeline_folds,
    naive_oversample,
    row_level_folds,
    smote_is_available,
    smote_like,
    summarize_pitfalls,
)
from src.reporting.plots import plot_p2_pitfall_inflation

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.core.config import BenchmarkConfig

logger = get_logger(__name__)

SplitMode = Literal["grouped", "row_level"]


def run_p2_pitfalls(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
    seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Quantify metric inflation for each isolated pitfall with seed-level CIs."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    base_seed = cfg.base.project.random_seed
    set_global_seed(base_seed)

    active_seeds = tuple(seeds) if seeds is not None else cfg.base.splits.seeds
    variant = cfg.pitfalls.reference_variant
    feature_set = cfg.pitfalls.reference_feature_set
    model_name = cfg.pitfalls.reference_model
    n_folds = cfg.base.splits.n_folds

    df_orig = load_raw_dataset(data_path=data_path, data_config=cfg.base.data)
    df_var = build_variant_dataframe(
        df_orig,
        variant,
        thresholds=cfg.thresholds.clean_primary,
        sensitivity_variants=variant_threshold_map(cfg),
    )
    manifest = load_split_manifest(cfg.base.splits.manifest_path)
    dev_df, _ = apply_holdout_split(df_var, manifest)

    eng = ClinicalFeatureEngineer(feature_set=feature_set)
    X_dev = eng.fit_transform(dev_df).to_numpy(dtype=np.float64)
    y_dev = dev_df[TARGET_COL].to_numpy(dtype=np.int64)

    df_raw = apply_raw_variant(df_orig)
    raw_dev, _ = apply_holdout_split(df_raw, manifest)
    dev_hashes = set(compute_feature_hashes(raw_dev).tolist())
    raw_orig_dev = df_orig[
        compute_feature_hashes(df_orig).isin(dev_hashes)
    ].reset_index(drop=True)
    eng_nodup = ClinicalFeatureEngineer(feature_set=feature_set)
    X_nodup = eng_nodup.fit_transform(raw_orig_dev).to_numpy(dtype=np.float64)
    y_nodup = raw_orig_dev[TARGET_COL].to_numpy(dtype=np.int64)

    rows: list[dict[str, Any]] = []
    for seed in active_seeds:
        grouped_folds = generate_grouped_cv_folds(dev_df, n_splits=n_folds, seed=seed)
        row_folds = row_level_folds(y_dev, n_folds=n_folds, seed=seed)

        for arm in ARMS:
            if arm.name not in cfg.pitfalls.pitfalls and arm.name != "clean_reference":
                continue

            arm_pipeline = partial(
                build_model_pipeline, model_name, feature_set, seed=seed
            )
            if arm.name == "clean_reference":
                rows.extend(
                    eval_pipeline_folds(
                        dev_df,
                        grouped_folds,
                        pipeline_factory=arm_pipeline,
                        seed=seed,
                        arm=arm,
                    )
                )
                continue

            if arm.name == "split_after_scaling":
                scaled = StandardScaler().fit_transform(X_dev)
                rows.extend(
                    eval_matrix_folds(
                        scaled,
                        y_dev,
                        row_folds,
                        estimator_factory=partial(
                            build_estimator, model_name, seed=seed
                        ),
                        seed=seed,
                        arm=arm,
                    )
                )
                continue

            if arm.name == "feature_select_before_split":
                top_k = min(8, X_dev.shape[1])
                scores = [
                    abs(float(np.corrcoef(X_dev[:, j], y_dev)[0, 1]))
                    for j in range(X_dev.shape[1])
                ]
                keep = np.argsort(scores)[-top_k:]
                rows.extend(
                    eval_matrix_folds(
                        X_dev[:, keep],
                        y_dev,
                        row_folds,
                        estimator_factory=partial(
                            build_estimator, model_name, seed=seed
                        ),
                        seed=seed,
                        arm=arm,
                    )
                )
                continue

            if arm.name in {"oversample_before_split", "smote_before_split"}:
                use_smote = arm.name == "smote_before_split" and smote_is_available()
                resampler = smote_like if use_smote else naive_oversample
                effective_arm = arm
                if arm.name == "smote_before_split" and not use_smote:
                    effective_arm = PitfallArm(
                        "random_oversampling_fallback",
                        "SMOTE unavailable; random minority oversampling "
                        "before CV split",
                        arm.split_mode,
                    )
                X_res, y_res = resampler(X_dev, y_dev, seed)
                rows.extend(
                    eval_matrix_folds(
                        X_res,
                        y_res,
                        row_level_folds(y_res, n_folds=n_folds, seed=seed),
                        estimator_factory=partial(
                            build_estimator, model_name, seed=seed
                        ),
                        seed=seed,
                        arm=effective_arm,
                    )
                )
                continue

            if arm.name == "no_dedup_leakage":
                nodup_folds = row_level_folds(y_nodup, n_folds=n_folds, seed=seed)
                rows.extend(
                    eval_matrix_folds(
                        X_nodup,
                        y_nodup,
                        nodup_folds,
                        estimator_factory=partial(
                            build_estimator, model_name, seed=seed
                        ),
                        seed=seed,
                        arm=arm,
                        overlap_source=raw_orig_dev,
                    )
                )
                continue

            if arm.name == "tune_on_test":
                tr_idx, va_idx = row_folds[0]
                best: dict[str, float] | None = None
                for depth in (3, 5, 7, 9, 12, 16):
                    estimator = build_estimator(model_name, seed=seed)
                    if hasattr(estimator, "max_depth"):
                        estimator.set_params(max_depth=depth)
                    estimator.fit(X_dev[tr_idx], y_dev[tr_idx])
                    probs = to_positive_probs(estimator.predict_proba(X_dev[va_idx]))
                    metrics = compute_classification_metrics(y_dev[va_idx], probs)
                    if best is None or metrics["auc"] > best["auc"]:
                        best = metrics
                if best is not None:
                    rows.append(
                        {
                            "pitfall": arm.name,
                            "mechanism": arm.mechanism,
                            "split_mode": arm.split_mode,
                            "seed": seed,
                            "fold": 0,
                            "n_train": len(tr_idx),
                            "n_val": len(va_idx),
                            "overlap_groups": 0,
                            **best,
                        }
                    )
                continue

            if arm.name == "calibrate_on_test":
                tr_idx, va_idx = row_folds[0]
                estimator = build_estimator(model_name, seed=seed)
                estimator.fit(X_dev[tr_idx], y_dev[tr_idx])
                probs = to_positive_probs(estimator.predict_proba(X_dev[va_idx]))
                logits = np.log(
                    np.clip(probs, 1e-6, 1 - 1e-6)
                    / (1.0 - np.clip(probs, 1e-6, 1 - 1e-6))
                ).reshape(-1, 1)
                calibrator = LogisticRegression(C=1e6, solver="lbfgs")
                calibrator.fit(logits, y_dev[va_idx])
                calibrated = calibrator.predict_proba(logits)[:, 1]
                metrics = compute_classification_metrics(y_dev[va_idx], calibrated)
                rows.append(
                    {
                        "pitfall": arm.name,
                        "mechanism": arm.mechanism,
                        "split_mode": arm.split_mode,
                        "seed": seed,
                        "fold": 0,
                        "n_train": len(tr_idx),
                        "n_val": len(va_idx),
                        "overlap_groups": 0,
                        **metrics,
                    }
                )
                continue

            if arm.name == "impute_impossible_before_split":
                imputed = dev_df.copy()
                ap_hi_median = float(dev_df["ap_hi"].median())
                ap_lo_median = float(dev_df["ap_lo"].median())
                impossible_hi = (dev_df["ap_hi"] <= 0) | (dev_df["ap_hi"] > 320)
                impossible_lo = (dev_df["ap_lo"] <= 0) | (dev_df["ap_lo"] > 220)
                imputed.loc[impossible_hi, "ap_hi"] = ap_hi_median
                imputed.loc[impossible_lo, "ap_lo"] = ap_lo_median
                rows.extend(
                    eval_pipeline_folds(
                        imputed.reset_index(drop=True),
                        row_level_folds(y_dev, n_folds=n_folds, seed=seed),
                        pipeline_factory=arm_pipeline,
                        seed=seed,
                        arm=arm,
                    )
                )

    per_fold_df = pd.DataFrame(rows)
    summary_df = summarize_pitfalls(
        per_fold_df,
        n_bootstrap=cfg.c3.significance.n_bootstrap,
        seed=base_seed,
    )

    out_dir = Path(cfg.base.outputs.p2_dir)
    save_dataframe_csv(per_fold_df, out_dir / "p2_pitfall_inflation.csv")
    save_dataframe_csv(summary_df, out_dir / "p2_summary.csv")
    fig_path = plot_p2_pitfall_inflation(
        summary_df, Path(cfg.base.outputs.figures_dir) / "p2"
    )

    payload = {
        "reference_auc": float(
            summary_df.loc[summary_df["pitfall"] == "clean_reference", "auc_mean"].iloc[
                0
            ]
        ),
        "summary": summary_df.to_dict(orient="records"),
        "figures": [fig_path],
    }
    save_json_with_provenance(
        payload,
        out_dir / "p2_summary.json",
        seed=base_seed,
        config=cfg.to_hashable_dict(),
    )
    logger.info("Phase P2 pitfall audit completed. Saved to %s", out_dir)
    return payload
