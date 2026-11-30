"""Pure helpers for Phase P8: candidates, bootstrap CIs, tables, and conformal."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from src.core.io import compute_config_hash, get_git_hash, is_git_dirty
from src.evaluation.bootstrap import stratified_bootstrap_ci
from src.evaluation.calibration_metrics import expected_calibration_error
from src.evaluation.significance import delong_roc_test, mcnemar_test
from src.evaluation.subgroups import (
    assign_subgroup_labels,
    encode_group_pair,
)
from src.models.registry import build_ensemble_pipeline, build_model_pipeline
from src.reporting.tables import save_paper_table
from src.uncertainty.mondrian import mondrian_conformal
from src.uncertainty.split_conformal import (
    calibrate_quantile,
    conformal_predict_sets,
    evaluate_prediction_sets,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.core.config import BenchmarkConfig
    from src.core.types import FeatureSetType

__all__ = [
    "bootstrap_ci_block",
    "build_candidate_pipeline",
    "conformal_rows",
    "copy_paper_assets",
    "export_upstream_latex_tables",
    "load_p1_tuned_params",
    "max_coverage_gap_pp",
    "pairwise_tests",
    "select_candidates",
    "validate_p8_prerequisites",
]

_P8_REQUIRED_ARTIFACTS: dict[str, tuple[str, ...]] = {
    "p0": (
        "audit_summary.json",
        "variant_summary.csv",
        "numeric_summary.csv",
        "threshold_sensitivity.csv",
        "split_manifest.json",
    ),
    "p1": (
        "p1_summary.json",
        "p1_per_fold_metrics.csv",
        "p1_summary_metrics.csv",
        "p1_tuned_params.json",
    ),
    "p2": ("p2_summary.json", "p2_pitfall_inflation.csv", "p2_summary.csv"),
    "p3": (
        "p3_summary.json",
        "p3_per_fold_calibration.csv",
        "p3_calibration_summary.csv",
    ),
    "p4": (
        "p4_summary.json",
        "p4_split_conformal.csv",
        "p4_split_conformal_summary.csv",
    ),
    "p5": (
        "p5_summary.json",
        "p5_per_fold_ablations.csv",
        "p5_ablation_summary.csv",
        "p5_significance_tests.csv",
    ),
    "p6": (
        "p6_summary.json",
        "p6_subgroup_metrics.csv",
        "p6_fairness_gaps.csv",
        "p6_coverage_fairness_tradeoff.csv",
    ),
    "p7": (
        "p7_summary.json",
        "p7_shap_global_importance.csv",
        "p7_grouped_importance.csv",
        "p7_clinical_direction_check.csv",
    ),
}


def select_candidates(
    cfg: BenchmarkConfig,
    candidates: Sequence[str] | None,
) -> list[dict[str, str]]:
    """Choose final candidates on dev-only P1 evidence, never on the holdout."""
    if candidates:
        return [
            {"variant": "CLEAN", "feature_set": "engineered", "model": name}
            for name in candidates
        ]

    summary_path = Path(cfg.base.outputs.p1_dir) / "p1_summary_metrics.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"P8 candidate selection requires P1 results; missing {summary_path}."
        )

    summary = pd.read_csv(summary_path)
    if summary.empty:
        raise ValueError(f"P1 candidate metrics are empty: {summary_path}")
    if (
        "auc_mean" not in summary.columns
        or not np.isfinite(pd.to_numeric(summary["auc_mean"], errors="coerce")).any()
    ):
        raise ValueError(f"P1 candidate metrics contain no finite AUC: {summary_path}")
    ranked = summary.sort_values("auc_mean", ascending=False)
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for record in ranked.to_dict(orient="records"):
        key = (
            str(record["variant"]),
            str(record["feature_set"]),
            str(record["model"]),
        )
        if key in seen:
            continue
        seen.add(key)
        rows.append({"variant": key[0], "feature_set": key[1], "model": key[2]})
        if len(rows) >= 3:
            break
    return rows


def validate_p8_prerequisites(cfg: BenchmarkConfig) -> list[str]:
    """Fail before holdout access unless complete, consistent P0-P7 outputs exist."""
    expected_config_hash = compute_config_hash(cfg.to_hashable_dict())
    expected_identity = (get_git_hash(), is_git_dirty())
    run_identity: tuple[str, bool] | None = None
    missing: list[str] = []
    phase_payloads: dict[str, dict[str, Any]] = {}

    for phase, filenames in _P8_REQUIRED_ARTIFACTS.items():
        phase_dir = Path(getattr(cfg.base.outputs, f"{phase}_dir"))
        for filename in filenames:
            path = phase_dir / filename
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(str(path))
        summary_path = phase_dir / f"{phase}_summary.json"
        if not summary_path.is_file():
            continue
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(
                f"Cannot read {phase} summary {summary_path}: {exc}"
            ) from exc
        provenance = payload.get("provenance")
        if not isinstance(provenance, dict):
            raise TypeError(f"{phase} summary has no provenance: {summary_path}")
        if provenance.get("config_hash") != expected_config_hash:
            raise ValueError(
                f"{phase} results were produced with a different config: {summary_path}"
            )
        identity = (str(provenance.get("git_hash")), bool(provenance.get("git_dirty")))
        if identity != expected_identity:
            raise ValueError(
                f"{phase} results were produced from a different Git state: "
                f"{summary_path}"
            )
        if run_identity is None:
            run_identity = identity
        elif identity != run_identity:
            raise ValueError(
                f"{phase} results do not share the same Git commit/dirty state "
                "as earlier phases."
            )
        phase_payloads[phase] = payload

    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "P8 requires completed P0-P7 outputs; missing or empty artifacts:\n"
            f"{formatted}\nRun the missing phases before confirming the holdout."
        )

    p1_summary = phase_payloads["p1"]
    if p1_summary.get("tuned") is not True:
        raise ValueError("P8 requires P1 to be run with Optuna tuning enabled.")
    expected_p1_plan = {
        "variants": list(cfg.models.variants),
        "feature_sets": list(cfg.models.feature_sets),
        "models": cfg.models.all_enabled_estimator_names(),
        "seeds": list(cfg.base.splits.seeds),
        "n_folds": cfg.base.splits.n_folds,
        "scalers": list(cfg.models.preprocessing.scaler_sensitivity),
    }
    incomplete = [
        key
        for key, expected in expected_p1_plan.items()
        if p1_summary.get(key) != expected
    ]
    if incomplete:
        raise ValueError(
            "P8 requires a complete tuned P1 run covering the configured plan; "
            f"incomplete fields: {', '.join(incomplete)}."
        )

    tuned_path = Path(cfg.base.outputs.p1_dir) / "p1_tuned_params.json"
    tuned_payload = json.loads(tuned_path.read_text(encoding="utf-8"))
    tuned_provenance = tuned_payload.get("provenance")
    if not isinstance(tuned_provenance, dict):
        raise TypeError(f"P1 tuned parameters have no provenance: {tuned_path}")
    tuned_identity = (
        str(tuned_provenance.get("git_hash")),
        bool(tuned_provenance.get("git_dirty")),
    )
    if (
        tuned_provenance.get("config_hash") != expected_config_hash
        or tuned_identity != expected_identity
    ):
        raise ValueError(f"P1 tuned parameters are stale or inconsistent: {tuned_path}")

    tuned_models = tuned_payload.get("tuned_models")
    if not isinstance(tuned_models, dict):
        raise TypeError(f"P1 tuned parameters have invalid structure: {tuned_path}")
    expected_tuned_keys = {
        f"{variant}__{feature_set}__{model_name}"
        for variant in cfg.models.variants
        for feature_set in cfg.models.feature_sets
        for model_name, spec in cfg.models.models.items()
        if spec.enabled
    }
    missing_tuned = sorted(expected_tuned_keys - set(tuned_models))
    if missing_tuned:
        raise ValueError(
            "P8 requires tuned parameters for every configured single model; "
            f"missing keys: {', '.join(missing_tuned)}."
        )
    malformed_tuned = [
        key
        for key in expected_tuned_keys
        if not isinstance(tuned_models[key], dict)
        or not isinstance(tuned_models[key].get("best_params"), dict)
    ]
    if malformed_tuned:
        raise ValueError(
            "P1 tuned-parameter records are malformed for: "
            f"{', '.join(sorted(malformed_tuned))}."
        )
    return list(_P8_REQUIRED_ARTIFACTS)


def load_p1_tuned_params(cfg: BenchmarkConfig) -> dict[str, dict[str, Any]]:
    """Load P1-tuned params so P8 refits the same candidate configuration."""
    path = Path(cfg.base.outputs.p1_dir) / "p1_tuned_params.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    tuned = payload.get("tuned_models", {})
    return {
        str(key): dict(record.get("best_params", {})) for key, record in tuned.items()
    }


def build_candidate_pipeline(
    cfg: BenchmarkConfig,
    model_name: str,
    feature_set: FeatureSetType,
    *,
    seed: int,
    variant: str,
    tuned_params: dict[str, dict[str, Any]],
) -> Any:
    """Build a single-model or soft-voting pipeline for a final candidate."""
    if model_name in cfg.models.models:
        return build_model_pipeline(
            model_name,
            feature_set,
            seed=seed,
            clf_params=tuned_params.get(f"{variant}__{feature_set}__{model_name}"),
        )

    ensemble = cfg.models.ensembles[model_name]
    member_params = {
        member: tuned_params.get(f"{variant}__{feature_set}__{member}")
        for member in ensemble.members
    }
    return build_ensemble_pipeline(
        ensemble.members,
        feature_set,
        seed=seed,
        params_by_model={
            name: params for name, params in member_params.items() if params
        },
        weights=ensemble.weights,
    )


def bootstrap_ci_block(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cfg: BenchmarkConfig,
    *,
    n_bootstrap: int,
) -> dict[str, float]:
    """Stratified bootstrap CIs for the four headline holdout metrics."""

    def _ece(labels: np.ndarray, probs: np.ndarray) -> float:
        return expected_calibration_error(
            labels,
            probs,
            n_bins=cfg.calibration.ece_n_bins,
            strategy=cfg.calibration.ece_strategy,
        )

    metrics = {
        "auc": lambda labels, probs: float(roc_auc_score(labels, probs)),
        "accuracy": lambda labels, probs: float(
            accuracy_score(labels, (probs >= 0.5).astype(np.int64))
        ),
        "brier": lambda labels, probs: float(brier_score_loss(labels, probs)),
        "ece": _ece,
    }
    output: dict[str, float] = {}
    for name, function in metrics.items():
        low, high = stratified_bootstrap_ci(
            y_true,
            y_prob,
            function,
            n_resamples=n_bootstrap,
            seed=cfg.base.project.random_seed,
        )
        output[f"{name}_ci_low"] = low
        output[f"{name}_ci_high"] = high
    return output


def copy_paper_assets(cfg: BenchmarkConfig, p8_dir: Path) -> list[str]:
    """Copy final tables and 300-dpi figures into the paper/ directory."""
    paper_dir = Path(cfg.base.outputs.paper_dir)
    table_dir = paper_dir / "tables"
    figure_dir = paper_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for path in sorted(p8_dir.glob("*")):
        if path.suffix.lower() in {".csv", ".tex"}:
            target = table_dir / path.name
            shutil.copy2(path, target)
            copied.append(str(target))

    figures_root = Path(cfg.base.outputs.figures_dir)
    if figures_root.is_dir():
        shutil.copytree(figures_root, figure_dir, dirs_exist_ok=True)
        copied.append(str(figure_dir))
    return copied


def export_upstream_latex_tables(cfg: BenchmarkConfig, p8_dir: Path) -> list[str]:
    """Export LaTeX tables from existing upstream artifacts when available."""
    exported: list[str] = []
    candidates = (
        (
            Path(cfg.base.outputs.p0_dir) / "variant_summary.csv",
            "table1_cohort",
            "Dataset variants, retained rows, and target balance.",
            "tab:cohort",
        ),
        (
            Path(cfg.base.outputs.p2_dir) / "p2_summary.csv",
            "table7_pitfalls",
            "Phase P2 metric distortion under common leakage pitfalls.",
            "tab:pitfalls",
        ),
        (
            Path(cfg.base.outputs.p5_dir) / "p5_ablation_summary.csv",
            "table6_ablation",
            "Phase P5 C3 ablation summary.",
            "tab:ablation",
        ),
    )
    for src_csv, stem, caption, label in candidates:
        if src_csv.is_file():
            frame = pd.read_csv(src_csv)
            _, tex_path = save_paper_table(
                frame,
                csv_path=p8_dir / f"{stem}.csv",
                tex_path=p8_dir / f"{stem}.tex",
                caption=caption,
                label=label,
            )
            exported.append(str(tex_path))
    return exported


def conformal_rows(
    cfg: BenchmarkConfig,
    *,
    variant: str,
    feature_set: str,
    model_name: str,
    axis: str,
    y_conf: np.ndarray,
    prob_conf: np.ndarray,
    y_test: np.ndarray,
    prob_test: np.ndarray,
    conf_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Build marginal + Mondrian coverage rows for one subgroup axis."""
    target_cov = cfg.conformal.coverage_targets[0]
    alpha = round(1.0 - target_cov, 6)
    q_hat = calibrate_quantile(y_conf, prob_conf, method="LAC", alpha=alpha)
    marginal_sets = conformal_predict_sets(prob_test, q_hat=q_hat, method="LAC")
    marginal = evaluate_prediction_sets(y_test, marginal_sets)

    sub_conf = assign_subgroup_labels(conf_df, subgroup_config=cfg.base.subgroups)
    sub_test = assign_subgroup_labels(test_df, subgroup_config=cfg.base.subgroups)
    cal_codes, test_codes, inv_map = encode_group_pair(sub_conf[axis], sub_test[axis])
    result = mondrian_conformal(
        y_cal=y_conf,
        y_prob_cal=prob_conf,
        groups_cal=cal_codes,
        y_test=y_test,
        y_prob_test=prob_test,
        groups_test=test_codes,
        method="LAC",
        alpha=alpha,
        seed=cfg.base.project.random_seed,
        min_group_size=cfg.conformal.mondrian_min_group_size,
    )

    rows: list[dict[str, Any]] = [
        {
            "variant": variant,
            "feature_set": feature_set,
            "model": model_name,
            "group_axis": axis,
            "group_value": "marginal",
            "target_coverage": target_cov,
            "coverage": marginal["coverage"],
            "mean_set_size": marginal["mean_set_size"],
            "singleton_rate": marginal["singleton_rate"],
            "n_cal_group": len(y_conf),
            "q_hat": q_hat,
            "status": "marginal",
        }
    ]
    for group_str, group_metrics in result["per_group_metrics"].items():
        group_code = int(group_str)
        rows.append(
            {
                "variant": variant,
                "feature_set": feature_set,
                "model": model_name,
                "group_axis": axis,
                "group_value": inv_map[group_code],
                "target_coverage": target_cov,
                "coverage": group_metrics["coverage"],
                "mean_set_size": group_metrics["mean_set_size"],
                "singleton_rate": group_metrics["singleton_rate"],
                "n_cal_group": result["per_group_n_cal"].get(group_code, 0),
                "q_hat": result["per_group_q_hat"].get(group_code),
                "status": result["per_group_status"].get(group_code, "unknown"),
            }
        )
    return rows


def pairwise_tests(
    prediction_cache: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """DeLong + McNemar comparisons for candidates sharing the same test rows."""
    keys = list(prediction_cache)
    rows: list[dict[str, Any]] = []
    for i, key_a in enumerate(keys):
        for key_b in keys[i + 1 :]:
            if key_a[0] != key_b[0]:
                continue
            y_a, prob_a = prediction_cache[key_a]
            y_b, prob_b = prediction_cache[key_b]
            if not np.array_equal(y_a, y_b):
                continue
            delong = delong_roc_test(y_a, prob_a, prob_b)
            mcnemar = mcnemar_test(
                y_a,
                (prob_a >= 0.5).astype(np.int64),
                (prob_b >= 0.5).astype(np.int64),
            )
            rows.append(
                {
                    "variant": key_a[0],
                    "model_a": f"{key_a[1]}__{key_a[2]}",
                    "model_b": f"{key_b[1]}__{key_b[2]}",
                    "auc_a": delong["auc_a"],
                    "auc_b": delong["auc_b"],
                    "auc_delta": delong["delta"],
                    "delong_p_value": delong["p_value"],
                    "mcnemar_statistic": mcnemar["statistic"],
                    "mcnemar_p_value": mcnemar["p_value"],
                }
            )
    return pd.DataFrame(rows)


def max_coverage_gap_pp(conformal_df: pd.DataFrame) -> float:
    """Largest within-axis empirical coverage gap, in percentage points."""
    if conformal_df.empty:
        return float("nan")
    subgroup = conformal_df[conformal_df["status"] != "marginal"]
    gaps: list[float] = []
    for _, group in subgroup.groupby(["variant", "feature_set", "model", "group_axis"]):
        if len(group) > 1:
            gaps.append(float(group["coverage"].max() - group["coverage"].min()))
    return float(max(gaps) * 100.0) if gaps else float("nan")
