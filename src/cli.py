"""Command-line interface for cvd-risk-prediction-benchmark phases (P0-P8)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

from src.core.config import load_benchmark_config
from src.pipelines import (
    run_p0_audit,
    run_p1_baselines,
    run_p2_pitfalls,
    run_p3_calibration,
    run_p4_conformal,
    run_p5_c3_ablations,
    run_p6_subgroups,
    run_p7_explainability,
    run_p8_paper_assets,
)
from src.reporting.manifest import build_run_manifest, verify_results_manifest

if TYPE_CHECKING:
    from collections.abc import Sequence


def _add_common_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--config-dir",
        default="configs",
        help="Directory containing YAML benchmark configs",
    )
    subparser.add_argument(
        "--data-path",
        default=None,
        help="Optional explicit path to cardio_train.csv",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI parser for phases ``p0``..``p8`` and ``all``."""
    parser = argparse.ArgumentParser(
        prog="cvd-benchmark",
        description="Leakage-free Cardiovascular Disease Risk Prediction Benchmark",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p0 = subparsers.add_parser("p0", help="Phase P0: EDA, data audit, and split lock")
    _add_common_args(p0)
    p0.add_argument("--config", default=None, help="Optional explicit base.yaml path")
    p0.add_argument(
        "--thresholds",
        default=None,
        help="Optional explicit clean_thresholds.yaml path",
    )

    p1 = subparsers.add_parser("p1", help="Phase P1: Repeated CV baseline suite")
    _add_common_args(p1)
    p1.add_argument("--variants", nargs="+", default=None)
    p1.add_argument("--feature-sets", nargs="+", default=None)
    p1.add_argument("--seeds", nargs="+", type=int, default=None)
    p1.add_argument("--models", nargs="+", default=None)
    p1.add_argument(
        "--tune",
        action="store_true",
        help="Run inner-CV Optuna tuning on the dedicated tuning split",
    )
    p1.add_argument("--scaler", default=None, choices=["standard", "robust", "none"])
    p1.add_argument(
        "--scaler-sensitivity",
        action="store_true",
        help=(
            "Compare every scaler listed in "
            "models.yaml preprocessing.scaler_sensitivity"
        ),
    )
    p1.add_argument(
        "--nested-sensitivity",
        action="store_true",
        help="Also run nested tuning on the top models (sensitivity analysis)",
    )

    p2 = subparsers.add_parser("p2", help="Phase P2: Leaky-pipeline pitfall audit")
    _add_common_args(p2)
    p2.add_argument("--seeds", nargs="+", type=int, default=None)

    p3 = subparsers.add_parser("p3", help="Phase P3: Post-hoc probability calibration")
    _add_common_args(p3)
    p3.add_argument("--variants", nargs="+", default=None)
    p3.add_argument("--model", default="lightgbm")
    p3.add_argument("--seeds", nargs="+", type=int, default=None)
    p3.add_argument("--max-folds", type=int, default=None)

    p4 = subparsers.add_parser(
        "p4", help="Phase P4: Split/Mondrian conformal & selective prediction"
    )
    _add_common_args(p4)
    p4.add_argument("--variants", nargs="+", default=["CLEAN"])
    p4.add_argument("--model", default="lightgbm")
    p4.add_argument("--seeds", nargs="+", type=int, default=None)
    p4.add_argument("--max-folds", type=int, default=None)

    p5 = subparsers.add_parser("p5", help="Phase P5: C3 ablations & significance tests")
    _add_common_args(p5)
    p5.add_argument("--seeds", nargs="+", type=int, default=None)
    p5.add_argument(
        "--feature-set",
        default="engineered",
        choices=["engineered", "engineered_extended"],
    )
    p5.add_argument("--no-noise-injection", action="store_true")

    p6 = subparsers.add_parser("p6", help="Phase P6: Subgroup fairness & trade-offs")
    _add_common_args(p6)
    p6.add_argument("--variants", nargs="+", default=["CLEAN"])
    p6.add_argument("--model", default="lightgbm")
    p6.add_argument("--seeds", nargs="+", type=int, default=None)
    p6.add_argument("--max-folds", type=int, default=None)

    p7 = subparsers.add_parser("p7", help="Phase P7: SHAP explainability & stability")
    _add_common_args(p7)
    p7.add_argument("--seeds", nargs="+", type=int, default=None)
    p7.add_argument(
        "--feature-set",
        default="engineered",
        choices=["engineered", "engineered_extended"],
    )

    p8 = subparsers.add_parser(
        "p8", help="Phase P8: Locked holdout test, LaTeX tables & Model Card"
    )
    _add_common_args(p8)
    p8.add_argument(
        "--confirm-holdout",
        action="store_true",
        help="Acknowledge that the locked test set is a one-shot resource",
    )
    p8.add_argument("--candidates", nargs="+", default=None)
    p8.add_argument(
        "--bootstrap",
        type=int,
        default=10_000,
        help="Stratified bootstrap resamples for holdout confidence intervals",
    )

    manifest = subparsers.add_parser(
        "manifest", help="Write results/manifest.json with hashes and versions"
    )
    _add_common_args(manifest)

    verify = subparsers.add_parser(
        "verify-results", help="Verify result artifacts against results/manifest.json"
    )
    verify.add_argument(
        "--manifest", default="results/manifest.json", help="Manifest path"
    )

    all_p = subparsers.add_parser(
        "all", help="Run phases P0 through P7; run P8 separately to use the holdout"
    )
    _add_common_args(all_p)
    all_p.add_argument(
        "--no-tune",
        dest="tune",
        action="store_false",
        default=True,
        help="Skip P1 tuning (exploratory run; P8 will reject incomplete results)",
    )
    all_p.add_argument(
        "--no-scaler-sensitivity",
        dest="scaler_sensitivity",
        action="store_false",
        default=True,
        help="Skip P1 scaler sensitivity (exploratory run; P8 will reject it)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch CLI subcommands."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "p0":
        run_p0_audit(
            config_dir=args.config_dir,
            base_config_path=args.config,
            thresholds_config_path=args.thresholds,
            data_path=args.data_path,
        )
    elif args.command == "p1":
        run_p1_baselines(
            config_dir=args.config_dir,
            data_path=args.data_path,
            variants=args.variants,
            feature_sets=args.feature_sets,
            seeds=args.seeds,
            models=args.models,
            tune=args.tune,
            scaler=args.scaler,
            scaler_sensitivity=args.scaler_sensitivity,
            nested_sensitivity=args.nested_sensitivity,
        )
    elif args.command == "p2":
        run_p2_pitfalls(
            config_dir=args.config_dir, data_path=args.data_path, seeds=args.seeds
        )
    elif args.command == "p3":
        run_p3_calibration(
            config_dir=args.config_dir,
            data_path=args.data_path,
            variants=args.variants,
            seeds=args.seeds,
            model_name=args.model,
            max_folds=args.max_folds,
        )
    elif args.command == "p4":
        run_p4_conformal(
            config_dir=args.config_dir,
            data_path=args.data_path,
            variants=args.variants,
            model_name=args.model,
            seeds=args.seeds,
            max_folds=args.max_folds,
        )
    elif args.command == "p5":
        run_p5_c3_ablations(
            config_dir=args.config_dir,
            data_path=args.data_path,
            seeds=args.seeds,
            feature_set=args.feature_set,
            run_noise_injection=not args.no_noise_injection,
        )
    elif args.command == "p6":
        run_p6_subgroups(
            config_dir=args.config_dir,
            data_path=args.data_path,
            variants=args.variants,
            model_name=args.model,
            seeds=args.seeds,
            max_folds=args.max_folds,
        )
    elif args.command == "p7":
        run_p7_explainability(
            config_dir=args.config_dir,
            data_path=args.data_path,
            seeds=args.seeds,
            feature_set=args.feature_set,
        )
    elif args.command == "p8":
        run_p8_paper_assets(
            config_dir=args.config_dir,
            data_path=args.data_path,
            candidates=args.candidates,
            confirm_holdout=args.confirm_holdout,
            n_bootstrap=args.bootstrap,
        )
    elif args.command == "manifest":
        cfg = load_benchmark_config(config_dir=args.config_dir)
        manifest_payload = build_run_manifest(cfg, data_path=args.data_path)
        manifest_path = Path(cfg.base.outputs.p0_dir).parent / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest_payload, indent=2, default=str), encoding="utf-8"
        )
        print(manifest_path)
    elif args.command == "verify-results":
        result = verify_results_manifest(args.manifest)
        print(json.dumps(result, indent=2))
        return 0 if result["ok"] else 1
    elif args.command == "all":
        run_p0_audit(config_dir=args.config_dir, data_path=args.data_path)
        run_p1_baselines(
            config_dir=args.config_dir,
            data_path=args.data_path,
            tune=args.tune,
            scaler_sensitivity=args.scaler_sensitivity,
        )
        run_p2_pitfalls(config_dir=args.config_dir, data_path=args.data_path)
        run_p3_calibration(config_dir=args.config_dir, data_path=args.data_path)
        run_p4_conformal(config_dir=args.config_dir, data_path=args.data_path)
        run_p5_c3_ablations(config_dir=args.config_dir, data_path=args.data_path)
        run_p6_subgroups(config_dir=args.config_dir, data_path=args.data_path)
        run_p7_explainability(config_dir=args.config_dir, data_path=args.data_path)
    else:
        parser.error(f"Unknown command: {args.command}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
