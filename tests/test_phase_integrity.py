"""Focused tests for phase integrity and explicit upstream-result requirements."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from src import cli
from src.core.config import load_benchmark_config
from src.pipelines.p2_helpers import summarize_pitfalls
from src.pipelines.p5_c3_ablations import _load_tuned_params
from src.pipelines.p8_helpers import select_candidates, validate_p8_prerequisites

if TYPE_CHECKING:
    from pathlib import Path


def test_pitfall_deltas_compare_seed_means_not_unmatched_fold_numbers() -> None:
    """Different split protocols must not be paired by their fold index."""
    rows = []
    values = {
        ("clean_reference", 42): (0.2, 0.8),
        ("clean_reference", 101): (0.8, 0.2),
        ("leaky_arm", 42): (0.8, 0.2),
        ("leaky_arm", 101): (0.2, 0.8),
    }
    for (pitfall, seed), aucs in values.items():
        for fold, auc in enumerate(aucs):
            rows.append(
                {
                    "pitfall": pitfall,
                    "mechanism": pitfall,
                    "seed": seed,
                    "fold": fold,
                    "auc": auc,
                    "accuracy": 0.5,
                    "brier": 0.25,
                    "ece": 0.1,
                    "overlap_groups": 0,
                }
            )
    summary = summarize_pitfalls(pd.DataFrame(rows), n_bootstrap=100, seed=3)
    leaky = summary.loc[summary["pitfall"] == "leaky_arm"].iloc[0]
    assert leaky["delta_auc_vs_clean"] == pytest.approx(0.0)
    assert leaky["delta_auc_ci_low"] == pytest.approx(0.0)
    assert leaky["delta_auc_ci_high"] == pytest.approx(0.0)
    assert leaky["verdict"] == "no_effect"


def test_p5_uses_tuned_params_for_requested_feature_set(tmp_path: Path) -> None:
    """An engineered run must not silently reuse extended-feature tuning."""
    cfg = load_benchmark_config()
    outputs = replace(cfg.base.outputs, p1_dir=tmp_path)
    base = replace(cfg.base, outputs=outputs)
    cfg = replace(cfg, base=base)
    (tmp_path / "p1_tuned_params.json").write_text(
        json.dumps(
            {
                "tuned_models": {
                    "CLEAN__engineered__lightgbm": {"best_params": {"max_depth": 4}},
                    "CLEAN__engineered_extended__lightgbm": {
                        "best_params": {"max_depth": 9}
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    params, source = _load_tuned_params(cfg, "CLEAN", "engineered")
    assert params == {"max_depth": 4}
    assert "CLEAN__engineered__lightgbm" in source


def test_p8_candidate_selection_never_falls_back_without_p1(tmp_path: Path) -> None:
    """Missing P1 evidence must fail instead of silently choosing LightGBM."""
    cfg = load_benchmark_config()
    outputs = replace(cfg.base.outputs, p1_dir=tmp_path)
    cfg = replace(cfg, base=replace(cfg.base, outputs=outputs))
    with pytest.raises(FileNotFoundError, match="requires P1 results"):
        select_candidates(cfg, candidates=None)


def test_p8_preflight_fails_before_creating_holdout_lock(tmp_path: Path) -> None:
    """Missing upstream artifacts must stop P8 before the one-shot lock is created."""
    cfg = load_benchmark_config()
    outputs = replace(
        cfg.base.outputs,
        **{f"p{index}_dir": tmp_path / f"p{index}" for index in range(8)},
    )
    cfg = replace(cfg, base=replace(cfg.base, outputs=outputs))

    with pytest.raises(FileNotFoundError, match="requires completed P0-P7"):
        validate_p8_prerequisites(cfg)
    assert not (tmp_path / "p8" / ".holdout_started").exists()


def test_cli_all_stops_before_one_shot_p8(monkeypatch: pytest.MonkeyPatch) -> None:
    """The all command must not touch the locked holdout after running P0-P7."""
    calls: list[str] = []
    for name in (
        "p0_audit",
        "p1_baselines",
        "p2_pitfalls",
        "p3_calibration",
        "p4_conformal",
        "p5_c3_ablations",
        "p6_subgroups",
        "p7_explainability",
    ):

        def fake_runner(*, _name: str = name, **_kwargs: object) -> None:
            calls.append(_name)

        monkeypatch.setattr(cli, f"run_{name}", fake_runner)

    def fake_p1_runner(**kwargs: object) -> None:
        assert kwargs["tune"] is True
        assert kwargs["scaler_sensitivity"] is True
        calls.append("p1_baselines")

    monkeypatch.setattr(cli, "run_p1_baselines", fake_p1_runner)
    monkeypatch.setattr(
        cli,
        "run_p8_paper_assets",
        lambda **_kwargs: calls.append("p8_paper_assets"),
    )

    assert cli.main(["all"]) == 0
    assert calls == [
        "p0_audit",
        "p1_baselines",
        "p2_pitfalls",
        "p3_calibration",
        "p4_conformal",
        "p5_c3_ablations",
        "p6_subgroups",
        "p7_explainability",
    ]
