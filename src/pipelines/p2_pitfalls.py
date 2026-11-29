"""Phase P2 pipeline: Pitfall audit quantifying metric inflation from leakage."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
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
    generate_grouped_cv_folds,
    load_split_manifest,
)
from src.data.variants import apply_raw_variant, build_variant_dataframe
from src.evaluation.metrics import compute_classification_metrics
from src.features.engineering import ClinicalFeatureEngineer
from src.models.registry import build_estimator, build_model_pipeline
from src.reporting.plots import plot_p2_pitfall_inflation

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from src.core.config import BenchmarkConfig

logger = get_logger(__name__)


def _naive_oversample_minority(
    X: np.ndarray, y: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Simple random minority oversampling (SMOTE-like pre-split pitfall)."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(y)
    minority_cls = int(np.argmin(counts))
    majority_n = int(counts.max())
    min_idx = np.flatnonzero(y == minority_cls)
    extra = rng.choice(min_idx, size=majority_n - len(min_idx), replace=True)
    idx = np.concatenate([np.arange(len(y)), extra])
    return X[idx], y[idx]


def _eval_cv_auc_acc(
    X_data: pd.DataFrame | np.ndarray,
    y_data: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    factory: Callable[[], Any],
) -> tuple[float, float]:
    aucs: list[float] = []
    accs: list[float] = []
    for tr_idx, va_idx in splits:
        model = factory()
        if isinstance(X_data, pd.DataFrame):
            X_tr: pd.DataFrame | np.ndarray = X_data.iloc[tr_idx]
            X_va: pd.DataFrame | np.ndarray = X_data.iloc[va_idx]
        else:
            X_tr = X_data[tr_idx]
            X_va = X_data[va_idx]
        model.fit(X_tr, y_data[tr_idx])
        probs = to_positive_probs(model.predict_proba(X_va))
        m = compute_classification_metrics(y_data[va_idx], probs)
        aucs.append(m["auc"])
        accs.append(m["accuracy"])
    return float(np.mean(aucs)), float(np.mean(accs))


def _pitfall_record(
    name: str,
    auc: float,
    acc: float,
    clean_auc: float,
    clean_acc: float,
    mechanism: str,
) -> dict[str, Any]:
    return {
        "pitfall": name,
        "auc": auc,
        "accuracy": acc,
        "auc_inflation_vs_clean": auc - clean_auc,
        "accuracy_inflation_vs_clean": acc - clean_acc,
        "mechanism": mechanism,
    }


def run_p2_pitfalls(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
) -> dict[str, Any]:
    """Deliberately reproduce 5 common leaky pipelines and compare vs. clean CV."""
    cfg = config or load_benchmark_config(config_dir=config_dir)
    seed = cfg.base.project.random_seed
    set_global_seed(seed)

    variant = cfg.pitfalls.reference_variant
    feature_set = cfg.pitfalls.reference_feature_set
    model_name = cfg.pitfalls.reference_model
    n_folds = cfg.base.splits.n_folds

    df_orig = load_raw_dataset(data_path=data_path, data_config=cfg.base.data)
    df_var = build_variant_dataframe(
        df_orig, variant, thresholds=cfg.thresholds.clean_primary
    )
    manifest = load_split_manifest(cfg.base.splits.manifest_path)
    dev_df, _ = apply_holdout_split(df_var, manifest)
    y_dev = dev_df[TARGET_COL].to_numpy(dtype=np.int64)

    clean_auc, clean_acc = _eval_cv_auc_acc(
        dev_df,
        y_dev,
        generate_grouped_cv_folds(dev_df, n_splits=n_folds, seed=seed),
        lambda: build_model_pipeline(model_name, feature_set, seed=seed),
    )

    eng = ClinicalFeatureEngineer(feature_set=feature_set)
    X_dev_eng = eng.fit_transform(dev_df).to_numpy(dtype=np.float64)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    rows: list[dict[str, Any]] = [
        _pitfall_record(
            "clean_reference_protocol",
            clean_auc,
            clean_acc,
            clean_auc,
            clean_acc,
            "Leakage-free grouped CV on dev cohort",
        )
    ]

    # 1) split_after_scaling
    X_scaled = StandardScaler().fit_transform(X_dev_eng)
    auc1, acc1 = _eval_cv_auc_acc(
        X_scaled,
        y_dev,
        list(skf.split(X_scaled, y_dev)),
        lambda: build_estimator(model_name, seed=seed),
    )
    rows.append(
        _pitfall_record(
            "split_after_scaling",
            auc1,
            acc1,
            clean_auc,
            clean_acc,
            "Scaler fit on all rows before CV split",
        )
    )

    # 2) smote_before_split
    X_os, y_os = _naive_oversample_minority(X_dev_eng, y_dev, seed=seed)
    auc2, acc2 = _eval_cv_auc_acc(
        X_os,
        y_os,
        list(skf.split(X_os, y_os)),
        lambda: build_estimator(model_name, seed=seed),
    )
    rows.append(
        _pitfall_record(
            "smote_before_split",
            auc2,
            acc2,
            clean_auc,
            clean_acc,
            "Pre-split resampling leaks duplicated rows across folds",
        )
    )

    # 3) no_dedup_leakage
    X_nodup = eng.fit_transform(df_orig).to_numpy(dtype=np.float64)
    y_nodup = df_orig[TARGET_COL].to_numpy(dtype=np.int64)
    auc3, acc3 = _eval_cv_auc_acc(
        X_nodup,
        y_nodup,
        list(skf.split(X_nodup, y_nodup)),
        lambda: build_estimator(model_name, seed=seed),
    )
    rows.append(
        _pitfall_record(
            "no_dedup_leakage",
            auc3,
            acc3,
            clean_auc,
            clean_acc,
            "Exact/feature duplicates appear in both train and val",
        )
    )

    # 4) tune_on_test
    tr_idx, va_idx = next(skf.split(X_dev_eng, y_dev))
    best_test_auc, best_test_acc = -1.0, 0.0
    for depth in (3, 5, 7, 9, 12, 16):
        clf = build_estimator(model_name, seed=seed)
        clf.set_params(max_depth=depth, n_estimators=400)
        clf.fit(X_dev_eng[tr_idx], y_dev[tr_idx])
        probs = to_positive_probs(clf.predict_proba(X_dev_eng[va_idx]))
        m = compute_classification_metrics(y_dev[va_idx], probs)
        if m["auc"] > best_test_auc:
            best_test_auc, best_test_acc = m["auc"], m["accuracy"]
    rows.append(
        _pitfall_record(
            "tune_on_test",
            best_test_auc,
            best_test_acc,
            clean_auc,
            clean_acc,
            "Model capacity chosen directly on evaluation fold",
        )
    )

    # 5) naive_impossible_values
    dev_raw, _ = apply_holdout_split(apply_raw_variant(df_orig), manifest)
    y_raw = dev_raw[TARGET_COL].to_numpy(dtype=np.int64)
    auc5, acc5 = _eval_cv_auc_acc(
        dev_raw,
        y_raw,
        generate_grouped_cv_folds(dev_raw, n_splits=n_folds, seed=seed),
        lambda: build_model_pipeline(model_name, feature_set, seed=seed),
    )
    rows.append(
        _pitfall_record(
            "naive_impossible_values",
            auc5,
            acc5,
            clean_auc,
            clean_acc,
            "Retaining impossible BP/anthropometrics distorts cohort",
        )
    )

    pitfall_df = pd.DataFrame(rows)
    out_dir = Path(cfg.base.outputs.p2_dir)
    save_dataframe_csv(pitfall_df, out_dir / "pitfall_inflation.csv")
    fig_path = plot_p2_pitfall_inflation(
        pitfall_df, Path(cfg.base.outputs.figures_dir) / "p2"
    )
    payload = {
        "clean_reference_auc": clean_auc,
        "pitfalls": rows,
        "figures": [fig_path],
    }
    save_json_with_provenance(
        payload,
        out_dir / "p2_summary.json",
        seed=seed,
        config=cfg.to_hashable_dict(),
    )
    logger.info("Phase P2 pitfall audit completed. Saved to %s", out_dir)
    return payload
