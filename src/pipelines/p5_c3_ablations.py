"""Phase P5 pipeline: C3 ablation with control arms, noise injection, and TOST."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.core.config import load_benchmark_config
from src.core.constants import TARGET_COL
from src.core.io import save_dataframe_csv, save_json_with_provenance
from src.core.logging import get_logger
from src.core.seeding import set_global_seed
from src.data.splitter import compute_feature_hashes, generate_repeated_cv_splits
from src.evaluation.metrics import (
    compute_classification_metrics,
    summarize_repeated_cv_metrics,
)
from src.models.registry import (
    build_model_pipeline,
    build_monotonic_gbdt,
    fit_and_predict_timed,
)
from src.noise.confident_learning import (
    compute_oof_probabilities_grouped,
    noise_robust_weights,
)
from src.pipelines.common import load_dev_cohort
from src.pipelines.p5_helpers import (
    known_conflict_report,
    lgbm_factory,
    noise_injection_experiment,
    paired_significance,
)
from src.reporting.plots import plot_p5_c3_ablations

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.core.config import BenchmarkConfig
    from src.core.types import FeatureSetType

logger = get_logger(__name__)

_METRIC_COLS: tuple[str, ...] = ("auc", "accuracy", "brier", "log_loss", "ece", "mce")
_ARM_LABELS: tuple[str, ...] = (
    "base",
    "mono",
    "cl",
    "mono_cl",
    "random_weight",
    "mono_random_weight",
)
_EQUIVALENCE_MARGIN = 0.005


def _load_tuned_params(
    cfg: BenchmarkConfig, variant: str
) -> tuple[dict[str, Any], str]:
    """Load P1-tuned LightGBM params when available; otherwise use defaults."""
    path = Path(cfg.base.outputs.p1_dir) / "p1_tuned_params.json"
    if not path.is_file():
        return {}, "defaults (p1_tuned_params.json missing)"
    payload = json.loads(path.read_text(encoding="utf-8"))
    tuned = payload.get("tuned_models", {})
    for feature_set in ("engineered_extended", "engineered"):
        key = f"{variant}__{feature_set}__lightgbm"
        if key in tuned:
            return dict(tuned[key]["best_params"]), f"{path.name}:{key}"
    return {}, "defaults (no matching tuned entry)"


def _known_conflict_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask for rows in feature-hash groups with conflicting labels."""
    hashes = compute_feature_hashes(df)
    frame = pd.DataFrame({"hash": hashes.to_numpy(), "y": df[TARGET_COL].to_numpy()})
    nunique = frame.groupby("hash")["y"].transform("nunique")
    return np.asarray(nunique > 1, dtype=bool)


def run_p5_c3_ablations(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
    seeds: Sequence[int] | None = None,
    feature_set: FeatureSetType = "engineered",
    run_noise_injection: bool = True,
) -> dict[str, Any]:
    """Run C3-A/B ablation arms, random-weight control, noise injection, and TOST."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    base_seed = cfg.base.project.random_seed
    set_global_seed(base_seed)
    if cfg.c3.label_noise.method != "confident_learning":
        raise ValueError(
            "Unsupported label_noise.method="
            f"{cfg.c3.label_noise.method!r}; expected 'confident_learning'."
        )

    active_seeds = tuple(seeds) if seeds is not None else cfg.base.splits.seeds
    n_folds = cfg.base.splits.n_folds
    dev_df = load_dev_cohort(cfg, "CLEAN", data_path=data_path)
    y_all = dev_df[TARGET_COL].to_numpy(dtype=np.int64)
    folds = generate_repeated_cv_splits(dev_df, n_folds=n_folds, seeds=active_seeds)
    tuned_params, params_source = _load_tuned_params(cfg, "CLEAN")

    records: list[dict[str, Any]] = []
    conflict_flags: list[np.ndarray] = []
    conflict_truth: list[np.ndarray] = []

    for seed, fold_idx, tr_idx, va_idx in folds:
        tr_df = dev_df.iloc[tr_idx].reset_index(drop=True)
        va_df = dev_df.iloc[va_idx]
        y_tr = y_all[tr_idx]
        y_va = y_all[va_idx]

        oof_probs = compute_oof_probabilities_grouped(
            partial(lgbm_factory, feature_set, seed),
            tr_df,
            n_folds=cfg.c3.label_noise.oof_folds,
            seed=seed,
        )
        cl_weights = noise_robust_weights(
            y_tr,
            oof_probs,
            action=cfg.c3.label_noise.action,
            downweight=cfg.c3.label_noise.downweight,
        )
        random_weights = np.random.default_rng(seed).permutation(cl_weights)
        noisy_fraction = float((cl_weights < 1.0).mean())

        conflict_flags.append(cl_weights < 1.0)
        conflict_truth.append(_known_conflict_mask(tr_df))

        arm_specs = (
            ("base", False, None),
            ("mono", True, None),
            ("cl", False, cl_weights),
            ("mono_cl", True, cl_weights),
            ("random_weight", False, random_weights),
            ("mono_random_weight", True, random_weights),
        )
        for label, use_monotonic, weights in arm_specs:
            pipe = (
                build_monotonic_gbdt(
                    feature_set,
                    seed=seed,
                    clf_params=tuned_params,
                )
                if use_monotonic
                else build_model_pipeline(
                    "lightgbm",
                    feature_set,
                    seed=seed,
                    clf_params=tuned_params,
                )
            )
            probs, train_time, infer_time = fit_and_predict_timed(
                pipe, tr_df, y_tr, va_df, sample_weight=weights
            )
            metrics = compute_classification_metrics(
                y_va,
                probs,
                n_bins=cfg.calibration.ece_n_bins,
                ece_strategy=cfg.calibration.ece_strategy,
            )
            records.append(
                {
                    "configuration": label,
                    "feature_set": feature_set,
                    "seed": seed,
                    "fold": fold_idx,
                    "noisy_fraction_flagged": (
                        noisy_fraction if weights is not None else 0.0
                    ),
                    "train_time_s": train_time,
                    "infer_time_s": infer_time,
                    **metrics,
                }
            )

    per_fold_df = pd.DataFrame(records)
    summary_df = summarize_repeated_cv_metrics(
        per_fold_df,
        group_cols=("configuration", "feature_set"),
        metric_cols=_METRIC_COLS,
        n_bootstrap=cfg.c3.significance.n_bootstrap,
        seed=base_seed,
    )

    sig_df = paired_significance(per_fold_df, n_folds=n_folds)
    conflict_df = known_conflict_report(conflict_flags, conflict_truth)

    noise_df = pd.DataFrame()
    noise_summary = pd.DataFrame()
    if run_noise_injection and cfg.c3.label_noise.enabled:
        noise_df, noise_summary = noise_injection_experiment(
            dev_df,
            y_all,
            folds,
            feature_set=feature_set,
            tuned_params=tuned_params,
            cfg=cfg,
        )

    out_dir = Path(cfg.base.outputs.p5_dir)
    save_dataframe_csv(per_fold_df, out_dir / "p5_per_fold_ablations.csv")
    save_dataframe_csv(summary_df, out_dir / "p5_ablation_summary.csv")
    save_dataframe_csv(sig_df, out_dir / "p5_significance_tests.csv")
    if not conflict_df.empty:
        save_dataframe_csv(conflict_df, out_dir / "p5_known_conflicts.csv")
    if not noise_df.empty:
        save_dataframe_csv(noise_df, out_dir / "p5_noise_injection.csv")
        save_dataframe_csv(noise_summary, out_dir / "p5_noise_injection_summary.csv")

    fig_path = plot_p5_c3_ablations(
        summary_df, Path(cfg.base.outputs.figures_dir) / "p5"
    )
    payload = {
        "params_source": params_source,
        "ablation_summary": summary_df.to_dict(orient="records"),
        "significance_tests": sig_df.to_dict(orient="records"),
        "noise_injection_summary": (
            noise_summary.to_dict(orient="records") if not noise_summary.empty else []
        ),
        "figures": [fig_path],
    }
    save_json_with_provenance(
        payload,
        out_dir / "p5_summary.json",
        seed=base_seed,
        config=cfg.to_hashable_dict(),
    )
    logger.info("Phase P5 C3 ablations completed. Saved to %s", out_dir)
    return payload
