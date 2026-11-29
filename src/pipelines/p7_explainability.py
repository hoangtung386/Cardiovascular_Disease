"""Phase P7 pipeline: SHAP global importance, cross-seed stability & clinical check."""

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
from src.data.splitter import generate_grouped_cv_folds
from src.explainability.shap_analysis import (
    clinical_direction_sanity_check,
    compute_rank_stability,
    compute_shap_summary,
)
from src.models.registry import build_monotonic_gbdt, transformed_feature_names
from src.pipelines.common import load_dev_cohort
from src.reporting.plots import plot_p7_shap_importance

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.core.config import BenchmarkConfig

logger = get_logger(__name__)


def run_p7_explainability(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
    seeds: Sequence[int] | None = None,
    max_samples: int = 1000,
) -> dict[str, Any]:
    """Compute SHAP importance, cross-seed rank stability, and direction check."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    base_seed = cfg.base.project.random_seed
    set_global_seed(base_seed)

    active_seeds = tuple(seeds) if seeds is not None else cfg.base.splits.seeds
    dev_df = load_dev_cohort(cfg, "CLEAN", data_path=data_path)
    tree_feature_names = transformed_feature_names(
        "engineered", dev_df.iloc[:10], model_family="tree"
    )

    importance_per_seed: dict[int, pd.Series] = {}
    all_seed_summaries: list[pd.DataFrame] = []

    for seed in active_seeds:
        tr_idx, va_idx = generate_grouped_cv_folds(
            dev_df, n_splits=cfg.base.splits.n_folds, seed=seed
        )[0]
        pipe = build_monotonic_gbdt(
            tree_feature_names,
            increasing=cfg.c3.monotonic_constraints.increasing,
            decreasing=cfg.c3.monotonic_constraints.decreasing,
            feature_set="engineered",
            seed=seed,
        )
        y_tr = dev_df.iloc[tr_idx][TARGET_COL].to_numpy(np.int64)
        pipe.fit(dev_df.iloc[tr_idx], y_tr)
        summary_df, _ = compute_shap_summary(
            pipe, dev_df.iloc[va_idx], max_samples=max_samples, seed=seed
        )
        summary_df["seed"] = seed
        all_seed_summaries.append(summary_df)
        importance_per_seed[seed] = summary_df.set_index("feature")["mean_abs_shap"]

    combined_df = pd.concat(all_seed_summaries, ignore_index=True)
    agg_df = (
        combined_df.groupby("feature", as_index=False)[
            ["mean_abs_shap", "mean_signed_shap", "direction_spearman_r"]
        ]
        .mean()
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    agg_df["rank"] = np.arange(1, len(agg_df) + 1)

    stability = compute_rank_stability(importance_per_seed)
    sanity_df = clinical_direction_sanity_check(
        agg_df,
        expected_positive=cfg.c3.monotonic_constraints.increasing,
        expected_negative=cfg.c3.monotonic_constraints.decreasing,
    )

    out_dir = Path(cfg.base.outputs.p7_dir)
    save_dataframe_csv(agg_df, out_dir / "p7_shap_global_importance.csv")
    save_dataframe_csv(sanity_df, out_dir / "p7_clinical_direction_check.csv")

    fig_path = plot_p7_shap_importance(
        agg_df, Path(cfg.base.outputs.figures_dir) / "p7"
    )
    payload = {
        "rank_stability": stability,
        "clinical_direction_all_matched": bool(
            sanity_df["matches_clinical_expectation"].all()
        )
        if not sanity_df.empty
        else False,
        "top_features": agg_df.head(10).to_dict(orient="records"),
        "figures": [fig_path],
    }
    save_json_with_provenance(
        payload,
        out_dir / "p7_summary.json",
        seed=base_seed,
        config=cfg.to_hashable_dict(),
    )
    logger.info("Phase P7 SHAP explainability completed. Saved to %s", out_dir)
    return payload
