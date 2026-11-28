"""Command-line interface for cvd-risk-prediction-benchmark phases."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from src.data.audit import run_p0_audit

if TYPE_CHECKING:
    from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI parser."""
    parser = argparse.ArgumentParser(
        prog="cvd-benchmark",
        description="Leakage-free Cardiovascular Disease Risk Prediction Benchmark",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p0_parser = subparsers.add_parser(
        "p0", help="Run Phase P0: EDA, data audit, and split lock"
    )
    p0_parser.add_argument(
        "--config", default="configs/base.yaml", help="Base YAML config path"
    )
    p0_parser.add_argument(
        "--thresholds",
        default="configs/clean_thresholds.yaml",
        help="CLEAN threshold YAML config path",
    )
    p0_parser.add_argument(
        "--data-path",
        default=None,
        help="Optional explicit path to cardio_train.csv",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch CLI subcommands."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "p0":
        run_p0_audit(
            base_config_path=args.config,
            thresholds_config_path=args.thresholds,
            data_path=args.data_path,
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
