"""Phase P5 pipeline: C3 ablations (Monotonic GBDT & Confident Learning) + tests."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.core.config import load_benchmark_config
from src.core.constants import TARGET_COL
from src.core.io import save_dataframe_csv, save_json_with_provenance
from src.core.logging import get_logger
from src.core.seeding import set_global_seed
from src.data.splitter import generate_repeated_cv_splits
from src.evaluation.metrics import (
    compute_classification_metrics,
    summarize_repeated_cv_metrics,
)
from src.evaluation.significance import (
    nadeau_bengio_corrected_ttest,
    wilcoxon_signed_rank_test,
)
from src.models.registry import (
    build_model_pipeline,
    build_monotonic_gbdt,
    fit_and_predict_timed,
    transformed_feature_names,
)
from src.noise.confident_learning import (
    compute_oof_probabilities_grouped,
    noise_robust_weights,
)
from src.pipelines.common import load_dev_cohort
from src.reporting.plots import plot_p5_c3_ablations

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.core.config import BenchmarkConfig

logger = get_logger(__name__)


def run_p5_c3_ablations(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
    seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Run C3-A (Monotonic GBDT) & C3-B (Confident Learning) ablations on CLEAN."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    base_seed = cfg.base.project.random_seed
    set_global_seed(base_seed)

    active_seeds = tuple(seeds) if seeds is not None else cfg.base.splits.seeds
    n_folds = cfg.base.splits.n_folds
    dev_df = load_dev_cohort(cfg, "CLEAN", data_path=data_path)
    y_all = dev_df[TARGET_COL].to_numpy(dtype=np.int64)

    tree_feature_names = transformed_feature_names(
        "engineered", dev_df.iloc[:10], model_family="tree"
    )
    folds = generate_repeated_cv_splits(dev_df, n_folds=n_folds, seeds=active_seeds)

    records: list[dict[str, Any]] = []
    for seed, fold_idx, tr_idx, va_idx in folds:
        tr_df = dev_df.iloc[tr_idx].reset_index(drop=True)
        va_df = dev_df.iloc[va_idx]
        y_tr = y_all[tr_idx]
        y_va = y_all[va_idx]

        def _make_oof_pipe(s: int = seed) -> Any:
            return build_model_pipeline("lightgbm", "engineered", seed=s)

        oof_probs = compute_oof_probabilities_grouped(
            _make_oof_pipe,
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
        noisy_frac = float((cl_weights < 1.0).mean())

        configs = (
            ("base_lightgbm", False, None),
            ("c3a_monotonic_lgbm", True, None),
            ("c3b_cl_reweight_lgbm", False, cl_weights),
            ("c3ab_monotonic_cl_lgbm", True, cl_weights),
        )

        for label, use_mono, weights in configs:
            if use_mono:
                pipe = build_monotonic_gbdt(
                    tree_feature_names,
                    increasing=cfg.c3.monotonic_constraints.increasing,
                    decreasing=cfg.c3.monotonic_constraints.decreasing,
                    feature_set="engineered",
                    seed=seed,
                )
            else:
                pipe = build_model_pipeline("lightgbm", "engineered", seed=seed)

            probs, train_t, infer_t = fit_and_predict_timed(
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
                    "seed": seed,
                    "fold": fold_idx,
                    "noisy_fraction_flagged": (
                        noisy_frac if weights is not None else 0.0
                    ),
                    "train_time_s": train_t,
                    "infer_time_s": infer_t,
                    **metrics,
                }
            )

    per_fold_df = pd.DataFrame(records)
    summary_df = summarize_repeated_cv_metrics(
        per_fold_df,
        group_cols=("configuration",),
        metric_cols=("auc", "accuracy", "brier", "log_loss", "ece"),
        n_bootstrap=cfg.c3.significance.n_bootstrap,
        seed=base_seed,
    )

    # Paired statistical tests vs. base_lightgbm.
    base_df = per_fold_df[per_fold_df["configuration"] == "base_lightgbm"].sort_values(
        ["seed", "fold"]
    )
    sig_rows: list[dict[str, Any]] = []
    alpha = cfg.c3.significance.alpha
    for label in (
        "c3a_monotonic_lgbm",
        "c3b_cl_reweight_lgbm",
        "c3ab_monotonic_cl_lgbm",
    ):
        cand_df = per_fold_df[per_fold_df["configuration"] == label].sort_values(
            ["seed", "fold"]
        )
        for metric in ("auc", "brier", "ece"):
            diffs = cand_df[metric].to_numpy() - base_df[metric].to_numpy()
            nb = nadeau_bengio_corrected_ttest(diffs, test_ratio=1.0 / n_folds)
            wx = wilcoxon_signed_rank_test(diffs)
            sig_rows.append(
                {
                    "comparison": f"{label}_vs_base",
                    "metric": metric,
                    "mean_diff": nb["mean_difference"],
                    "nb_t_stat": nb["t_stat"],
                    "nb_p_value": nb["p_value"],
                    "wilcoxon_p_value": wx["p_value"],
                    "significant_at_alpha": bool(nb["p_value"] < alpha),
                }
            )
    sig_df = pd.DataFrame(sig_rows)

    out_dir = Path(cfg.base.outputs.p5_dir)
    save_dataframe_csv(per_fold_df, out_dir / "p5_per_fold_ablations.csv")
    save_dataframe_csv(summary_df, out_dir / "p5_ablation_summary.csv")
    save_dataframe_csv(sig_df, out_dir / "p5_significance_tests.csv")

    fig_path = plot_p5_c3_ablations(
        summary_df, Path(cfg.base.outputs.figures_dir) / "p5"
    )
    payload = {
        "ablation_summary": summary_df.to_dict(orient="records"),
        "significance_tests": sig_rows,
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
