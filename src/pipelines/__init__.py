"""Phase orchestration pipelines (P0 through P8)."""

from __future__ import annotations

from src.pipelines.p0_audit import run_p0_audit
from src.pipelines.p1_baselines import run_p1_baselines
from src.pipelines.p2_pitfalls import run_p2_pitfalls
from src.pipelines.p3_calibration import run_p3_calibration
from src.pipelines.p4_conformal import run_p4_conformal
from src.pipelines.p5_c3_ablations import run_p5_c3_ablations
from src.pipelines.p6_subgroups import run_p6_subgroups
from src.pipelines.p7_explainability import run_p7_explainability
from src.pipelines.p8_paper_assets import run_p8_paper_assets

__all__ = [
    "run_p0_audit",
    "run_p1_baselines",
    "run_p2_pitfalls",
    "run_p3_calibration",
    "run_p4_conformal",
    "run_p5_c3_ablations",
    "run_p6_subgroups",
    "run_p7_explainability",
    "run_p8_paper_assets",
]
