"""End-to-end CLI smoke tests covering P0 through P8 on isolated synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.cli import main
from src.pipelines.p2_helpers import smote_is_available


def _write_synthetic_csv(path: Path, n: int = 400, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    ap_hi = rng.integers(95, 175, size=n)
    ap_lo = np.minimum(ap_hi - 15, rng.integers(55, 100, size=n))
    ap_hi[0], ap_lo[0] = 120, 1100
    ap_hi[1], ap_lo[1] = 12, 80
    df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "age": rng.integers(14000, 23500, size=n),
            "gender": rng.integers(1, 3, size=n),
            "height": rng.integers(150, 190, size=n),
            "weight": rng.uniform(50.0, 100.0, size=n),
            "ap_hi": ap_hi,
            "ap_lo": ap_lo,
            "cholesterol": rng.integers(1, 4, size=n),
            "gluc": rng.integers(1, 4, size=n),
            "smoke": rng.integers(0, 2, size=n),
            "alco": rng.integers(0, 2, size=n),
            "active": rng.integers(0, 2, size=n),
            "cardio": rng.integers(0, 2, size=n),
        }
    )
    df.to_csv(path, sep=";", index=False)


def _write_temp_config_dir(tmp_path: Path) -> Path:
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    res_dir = tmp_path / "results"
    fig_dir = tmp_path / "figures"
    docs_dir = tmp_path / "docs"

    (cfg_dir / "base.yaml").write_text(
        "\n".join(
            [
                "project:",
                "  name: smoke-test",
                "  random_seed: 42",
                "data:",
                "  candidate_paths: []",
                "  kaggle_glob: ''",
                "  delimiter: ';'",
                "  expected_columns: [id, age, gender, height, weight, ap_hi, ap_lo, "
                "cholesterol, gluc, smoke, alco, active, cardio]",
                "  target_col: cardio",
                "  id_col: id",
                "splits:",
                "  test_size: 0.15",
                "  n_folds: 3",
                "  seeds: [42]",
                "  cal_fraction_within_train: 0.25",
                f"  manifest_path: {res_dir / 'p0_audit' / 'split_manifest.json'}",
                "subgroups:",
                "  age_bins: [0.0, 45.0, 55.0, 120.0]",
                "  age_labels: ['<45', '45-54', '55+']",
                "  group_columns: [sex, age_band, bp_group]",
                "outputs:",
                f"  p0_dir: {res_dir / 'p0_audit'}",
                f"  p1_dir: {res_dir / 'p1_baselines'}",
                f"  p2_dir: {res_dir / 'p2_pitfalls'}",
                f"  p3_dir: {res_dir / 'p3_calibration'}",
                f"  p4_dir: {res_dir / 'p4_conformal'}",
                f"  p5_dir: {res_dir / 'p5_c3_ablations'}",
                f"  p6_dir: {res_dir / 'p6_subgroups'}",
                f"  p7_dir: {res_dir / 'p7_explainability'}",
                f"  p8_dir: {res_dir / 'p8_paper_tables'}",
                f"  figures_dir: {fig_dir}",
                f"  figures_p0_dir: {fig_dir / 'p0'}",
                f"  data_card_path: {docs_dir / 'DATA_CARD.md'}",
                f"  model_card_path: {docs_dir / 'MODEL_CARD.md'}",
                f"  paper_dir: {tmp_path / 'paper'}",
            ]
        ),
        encoding="utf-8",
    )
    for fname in (
        "clean_thresholds.yaml",
        "models.yaml",
        "calibration.yaml",
        "conformal.yaml",
        "c3_experiments.yaml",
        "pitfalls.yaml",
    ):
        src_text = Path("configs", fname).read_text(encoding="utf-8")
        if fname == "models.yaml":
            model_config = yaml.safe_load(src_text)
            model_config["variants"] = ["CLEAN"]
            model_config["feature_sets"] = ["engineered"]
            model_config["models"] = {
                name: model_config["models"][name]
                for name in ("logistic_regression", "lightgbm")
            }
            model_config["ensembles"] = {}
            model_config["preprocessing"]["scaler_sensitivity"] = ["standard"]
            model_config["tuning"]["optuna"]["n_trials"] = 3
            model_config["tuning"]["optuna"]["inner_folds"] = 3
            src_text = yaml.safe_dump(model_config, sort_keys=False)
        (cfg_dir / fname).write_text(src_text, encoding="utf-8")
    return cfg_dir


def test_cli_p0_to_p8_end_to_end_smoke(tmp_path: Path) -> None:
    """Run all CLI phases P0-P8 on a synthetic dataset in tmp_path."""
    csv_path = tmp_path / "cardio.csv"
    _write_synthetic_csv(csv_path, n=400, seed=42)
    cfg_dir = _write_temp_config_dir(tmp_path)

    assert main(["p0", "--config-dir", str(cfg_dir), "--data-path", str(csv_path)]) == 0
    assert (
        main(
            [
                "p1",
                "--config-dir",
                str(cfg_dir),
                "--data-path",
                str(csv_path),
                "--variants",
                "CLEAN",
                "--feature-sets",
                "engineered",
                "--models",
                "logistic_regression",
                "lightgbm",
                "--tune",
                "--scaler-sensitivity",
            ]
        )
        == 0
    )
    assert main(["p2", "--config-dir", str(cfg_dir), "--data-path", str(csv_path)]) == 0
    assert (
        main(
            [
                "p3",
                "--config-dir",
                str(cfg_dir),
                "--data-path",
                str(csv_path),
                "--variants",
                "RAW",
                "CLEAN",
            ]
        )
        == 0
    )
    assert main(["p4", "--config-dir", str(cfg_dir), "--data-path", str(csv_path)]) == 0
    assert (
        main(
            [
                "p5",
                "--config-dir",
                str(cfg_dir),
                "--data-path",
                str(csv_path),
                "--seeds",
                "42",
                "101",
            ]
        )
        == 0
    )
    assert main(["p6", "--config-dir", str(cfg_dir), "--data-path", str(csv_path)]) == 0
    assert (
        main(
            [
                "p7",
                "--config-dir",
                str(cfg_dir),
                "--data-path",
                str(csv_path),
                "--seeds",
                "42",
                "101",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "p8",
                "--config-dir",
                str(cfg_dir),
                "--data-path",
                str(csv_path),
                "--confirm-holdout",
            ]
        )
        == 0
    )

    p0_audit = json.loads(
        (tmp_path / "results" / "p0_audit" / "audit_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert "git_dirty" in p0_audit["provenance"]
    assert (tmp_path / "docs" / "DATA_CARD.md").is_file()
    assert (tmp_path / "docs" / "MODEL_CARD.md").is_file()
    assert (tmp_path / "results" / "p1_baselines" / "p1_tuned_params.json").is_file()
    p2_pitfalls = pd.read_csv(
        tmp_path / "results" / "p2_pitfalls" / "p2_pitfall_inflation.csv"
    )
    if smote_is_available():
        assert "smote_before_split" in set(p2_pitfalls["pitfall"])
    else:
        assert "random_oversampling_fallback" in set(p2_pitfalls["pitfall"])
        assert "smote_before_split" not in set(p2_pitfalls["pitfall"])
    p3_reliability = pd.read_csv(
        tmp_path / "results" / "p3_calibration" / "p3_subgroup_reliability.csv"
    )
    assert set(p3_reliability["variant"]) == {"RAW", "CLEAN"}
    p4_risk_curve = pd.read_csv(
        tmp_path / "results" / "p4_conformal" / "p4_risk_coverage_curve.csv"
    )
    assert set(p4_risk_curve["method"]) == {"LAC"}
    assert (
        tmp_path / "results" / "p8_paper_tables" / "table_p8_final_holdout.tex"
    ).is_file()
    holdout_lock = json.loads(
        (tmp_path / "results" / "p8_paper_tables" / ".holdout_started").read_text(
            encoding="utf-8"
        )
    )
    assert holdout_lock["status"] == "completed"
    assert (
        main(
            [
                "verify-results",
                "--manifest",
                str(tmp_path / "results" / "manifest.json"),
            ]
        )
        == 0
    )
    with pytest.raises(RuntimeError, match="already been consumed"):
        main(
            [
                "p8",
                "--config-dir",
                str(cfg_dir),
                "--data-path",
                str(csv_path),
                "--confirm-holdout",
            ]
        )
    with pytest.raises(RuntimeError, match="already been consumed"):
        main(["p0", "--config-dir", str(cfg_dir), "--data-path", str(csv_path)])
