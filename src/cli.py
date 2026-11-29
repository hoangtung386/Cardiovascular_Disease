"""Command-line interface for cvd-risk-prediction-benchmark phases (P0-P8)."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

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
    p1.add_argument("--variants", nargs="+", default=None, choices=["RAW", "CLEAN"])
    p1.add_argument(
        "--feature-sets", nargs="+", default=None, choices=["raw_only", "engineered"]
    )
    p1.add_argument("--seeds", nargs="+", type=int, default=None)
    p1.add_argument("--models", nargs="+", default=None)
    p1.add_argument(
        "--tune",
        action="store_true",
        help="Run inner-CV Optuna tuning before outer repeated CV",
    )

    p2 = subparsers.add_parser("p2", help="Phase P2: Leaky-pipeline pitfall audit")
    _add_common_args(p2)

    p3 = subparsers.add_parser("p3", help="Phase P3: Post-hoc probability calibration")
    _add_common_args(p3)
    p3.add_argument("--variants", nargs="+", default=None, choices=["RAW", "CLEAN"])
    p3.add_argument("--model", default="lightgbm")

    p4 = subparsers.add_parser(
        "p4", help="Phase P4: Split/Mondrian conformal & selective prediction"
    )
    _add_common_args(p4)
    p4.add_argument("--model", default="lightgbm")

    p5 = subparsers.add_parser("p5", help="Phase P5: C3 ablations & significance tests")
    _add_common_args(p5)
    p5.add_argument("--seeds", nargs="+", type=int, default=None)

    p6 = subparsers.add_parser("p6", help="Phase P6: Subgroup fairness & trade-offs")
    _add_common_args(p6)
    p6.add_argument("--model", default="lightgbm")

    p7 = subparsers.add_parser("p7", help="Phase P7: SHAP explainability & stability")
    _add_common_args(p7)
    p7.add_argument("--seeds", nargs="+", type=int, default=None)

    p8 = subparsers.add_parser(
        "p8", help="Phase P8: Locked holdout test, LaTeX tables & Model Card"
    )
    _add_common_args(p8)

    all_p = subparsers.add_parser(
        "all", help="Run all phases P0 through P8 sequentially"
    )
    _add_common_args(all_p)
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
        )
    elif args.command == "p2":
        run_p2_pitfalls(config_dir=args.config_dir, data_path=args.data_path)
    elif args.command == "p3":
        run_p3_calibration(
            config_dir=args.config_dir,
            data_path=args.data_path,
            variants=args.variants,
            model_name=args.model,
        )
    elif args.command == "p4":
        run_p4_conformal(
            config_dir=args.config_dir,
            data_path=args.data_path,
            model_name=args.model,
        )
    elif args.command == "p5":
        run_p5_c3_ablations(
            config_dir=args.config_dir,
            data_path=args.data_path,
            seeds=args.seeds,
        )
    elif args.command == "p6":
        run_p6_subgroups(
            config_dir=args.config_dir,
            data_path=args.data_path,
            model_name=args.model,
        )
    elif args.command == "p7":
        run_p7_explainability(
            config_dir=args.config_dir,
            data_path=args.data_path,
            seeds=args.seeds,
        )
    elif args.command == "p8":
        run_p8_paper_assets(config_dir=args.config_dir, data_path=args.data_path)
    elif args.command == "all":
        run_p0_audit(config_dir=args.config_dir, data_path=args.data_path)
        run_p1_baselines(config_dir=args.config_dir, data_path=args.data_path)
        run_p2_pitfalls(config_dir=args.config_dir, data_path=args.data_path)
        run_p3_calibration(config_dir=args.config_dir, data_path=args.data_path)
        run_p4_conformal(config_dir=args.config_dir, data_path=args.data_path)
        run_p5_c3_ablations(config_dir=args.config_dir, data_path=args.data_path)
        run_p6_subgroups(config_dir=args.config_dir, data_path=args.data_path)
        run_p7_explainability(config_dir=args.config_dir, data_path=args.data_path)
        run_p8_paper_assets(config_dir=args.config_dir, data_path=args.data_path)
    else:
        parser.error(f"Unknown command: {args.command}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
