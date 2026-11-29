"""YAML configuration loader and cross-file schema validator."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from src.core.config_schema import (
    APSConfig,
    BaseConfig,
    BenchmarkConfig,
    C3ExperimentsConfig,
    CalibrationConfig,
    CleanThresholds,
    ConformalConfig,
    DataConfig,
    EnsembleConfig,
    LabelNoiseConfig,
    ModelsConfig,
    ModelSpec,
    MonotonicConfig,
    OutputsConfig,
    PitfallsConfig,
    PreprocessingConfig,
    ProjectConfig,
    SignificanceConfig,
    SplitConfig,
    SubgroupConfig,
    ThresholdsConfig,
    TuningConfig,
)
from src.core.constants import ID_COL, TARGET_COL
from src.core.io import load_yaml

if TYPE_CHECKING:
    from src.core.types import (
        BinningStrategy,
        CalibrationMethodName,
        ConformalMethod,
        FeatureSetType,
        ModelFamily,
        NoiseAction,
        ScalerType,
        VariantName,
    )

__all__ = [
    "APSConfig",
    "BaseConfig",
    "BenchmarkConfig",
    "C3ExperimentsConfig",
    "CalibrationConfig",
    "CleanThresholds",
    "ConformalConfig",
    "DataConfig",
    "EnsembleConfig",
    "LabelNoiseConfig",
    "ModelSpec",
    "ModelsConfig",
    "MonotonicConfig",
    "OutputsConfig",
    "PitfallsConfig",
    "PreprocessingConfig",
    "ProjectConfig",
    "SignificanceConfig",
    "SplitConfig",
    "SubgroupConfig",
    "ThresholdsConfig",
    "TuningConfig",
    "load_benchmark_config",
]

_VALID_MODEL_FAMILIES = {"linear", "tree"}
_VALID_SCALERS = {"standard", "robust", "none"}
_VALID_CLEAN_MODES = {"absolute", "quantile"}
_VALID_VARIANTS = {
    "RAW",
    "CLEAN",
    "CLEAN_WIDE",
    "CLEAN_REPAIR",
    "CLEAN_QUANTILE_P4",
    "CLEAN_STRICT_AHA",
}


def _parse_base_config(raw: dict[str, Any]) -> BaseConfig:
    proj = raw["project"]
    data = raw["data"]
    splits = raw["splits"]
    subgroups = raw["subgroups"]
    outputs = raw["outputs"]

    return BaseConfig(
        project=ProjectConfig(
            name=str(proj["name"]),
            random_seed=int(proj["random_seed"]),
            strict_validity_checks=bool(proj.get("strict_validity_checks", True)),
        ),
        data=DataConfig(
            candidate_paths=tuple(str(p) for p in data["candidate_paths"]),
            kaggle_glob=str(data["kaggle_glob"]),
            delimiter=str(data["delimiter"]),
            expected_columns=tuple(str(c) for c in data["expected_columns"]),
            target_col=str(data["target_col"]),
            id_col=str(data["id_col"]),
        ),
        splits=SplitConfig(
            test_size=float(splits["test_size"]),
            n_folds=int(splits["n_folds"]),
            seeds=tuple(int(s) for s in splits["seeds"]),
            cal_fraction_within_train=float(splits["cal_fraction_within_train"]),
            conf_fraction_within_train=float(
                splits.get("conf_fraction_within_train", 0.25)
            ),
            manifest_path=Path(splits["manifest_path"]),
        ),
        subgroups=SubgroupConfig(
            age_bins=tuple(float(b) for b in subgroups["age_bins"]),
            age_labels=tuple(str(lbl) for lbl in subgroups["age_labels"]),
            group_columns=tuple(str(c) for c in subgroups["group_columns"]),
        ),
        outputs=OutputsConfig(
            p0_dir=Path(outputs["p0_dir"]),
            p1_dir=Path(outputs["p1_dir"]),
            p2_dir=Path(outputs["p2_dir"]),
            p3_dir=Path(outputs["p3_dir"]),
            p4_dir=Path(outputs["p4_dir"]),
            p5_dir=Path(outputs["p5_dir"]),
            p6_dir=Path(outputs["p6_dir"]),
            p7_dir=Path(outputs["p7_dir"]),
            p8_dir=Path(outputs["p8_dir"]),
            figures_dir=Path(outputs["figures_dir"]),
            figures_p0_dir=Path(outputs["figures_p0_dir"]),
            data_card_path=Path(outputs["data_card_path"]),
            model_card_path=Path(outputs["model_card_path"]),
            paper_dir=Path(outputs.get("paper_dir", "paper")),
        ),
    )


def _parse_models_config(raw: dict[str, Any]) -> ModelsConfig:
    model_specs: dict[str, ModelSpec] = {}
    for name, cfg in raw["models"].items():
        family = cast("ModelFamily", str(cfg["family"]))
        if family not in _VALID_MODEL_FAMILIES:
            raise ValueError(f"Invalid model family {family!r} for {name!r}")
        model_specs[str(name)] = ModelSpec(
            name=str(name),
            enabled=bool(cfg.get("enabled", True)),
            family=family,
        )

    ensembles: dict[str, EnsembleConfig] = {}
    for name, cfg in raw.get("ensembles", {}).items():
        members = tuple(str(m) for m in cfg.get("members", []))
        unknown = [m for m in members if m not in model_specs]
        if unknown:
            raise ValueError(f"Ensemble {name!r} references unknown members {unknown}")
        raw_weights = cfg.get("weights")
        weights = (
            tuple(float(w) for w in raw_weights) if raw_weights is not None else None
        )
        if weights is not None and len(weights) != len(members):
            raise ValueError(
                f"Ensemble {name!r} has {len(members)} members but "
                f"{len(weights)} weights."
            )
        ensembles[str(name)] = EnsembleConfig(
            enabled=bool(cfg.get("enabled", False)),
            members=members,
            weights=weights,
        )

    raw_prep = raw.get("preprocessing", {})
    scaler = str(raw_prep.get("scaler", "standard"))
    sensitivity = tuple(
        str(s) for s in raw_prep.get("scaler_sensitivity", ["standard", "robust"])
    )
    if scaler not in _VALID_SCALERS:
        raise ValueError(f"Invalid preprocessing.scaler={scaler!r}")
    invalid_sensitivity = [s for s in sensitivity if s not in _VALID_SCALERS]
    if invalid_sensitivity:
        raise ValueError(
            f"Invalid preprocessing.scaler_sensitivity={invalid_sensitivity}"
        )

    opt = raw["tuning"]["optuna"]
    tuning_raw = raw["tuning"]
    return ModelsConfig(
        variants=tuple(cast("VariantName", str(v)) for v in raw["variants"]),
        feature_sets=tuple(cast("FeatureSetType", str(f)) for f in raw["feature_sets"]),
        models=model_specs,
        tuning=TuningConfig(
            n_trials=int(opt["n_trials"]),
            inner_folds=int(opt["inner_folds"]),
            inner_seeds=tuple(int(s) for s in opt["inner_seeds"]),
            metric=str(opt["metric"]),
            direction=str(opt["direction"]),
            tune_fraction=float(tuning_raw.get("tune_fraction", 0.20)),
            nested_sensitivity_models=tuple(
                str(m) for m in tuning_raw.get("nested_sensitivity_models", [])
            ),
        ),
        preprocessing=PreprocessingConfig(
            scaler=cast("ScalerType", scaler),
            scaler_sensitivity=cast("tuple[ScalerType, ...]", sensitivity),
        ),
        ensembles=ensembles,
    )


def _validate_benchmark_config(cfg: BenchmarkConfig) -> None:
    if cfg.base.data.target_col != TARGET_COL:
        raise ValueError(
            f"data.target_col must be {TARGET_COL!r}, got {cfg.base.data.target_col!r}"
        )
    if cfg.base.data.id_col != ID_COL:
        raise ValueError(
            f"data.id_col must be {ID_COL!r}, got {cfg.base.data.id_col!r}"
        )
    if not 0.05 <= cfg.base.splits.test_size <= 0.5:
        raise ValueError(
            f"test_size must be in [0.05, 0.5], got {cfg.base.splits.test_size}"
        )
    if not 0.05 <= cfg.base.splits.cal_fraction_within_train <= 0.5:
        raise ValueError(
            "cal_fraction_within_train must be in [0.05, 0.5], "
            f"got {cfg.base.splits.cal_fraction_within_train}"
        )
    if not 0.05 <= cfg.base.splits.conf_fraction_within_train <= 0.5:
        raise ValueError(
            "conf_fraction_within_train must be in [0.05, 0.5], "
            f"got {cfg.base.splits.conf_fraction_within_train}"
        )
    total_fraction = (
        cfg.base.splits.cal_fraction_within_train
        + cfg.base.splits.conf_fraction_within_train
    )
    if total_fraction >= 1.0:
        raise ValueError(
            "cal_fraction_within_train + conf_fraction_within_train must be < 1, "
            f"got {total_fraction:.3f}"
        )
    if cfg.base.splits.n_folds < 2:
        raise ValueError("splits.n_folds must be >= 2.")
    if not cfg.base.splits.seeds:
        raise ValueError("splits.seeds cannot be empty.")
    if not 0.0 < cfg.models.tuning.tune_fraction < 1.0:
        raise ValueError("tuning.tune_fraction must be in (0, 1).")
    if len(cfg.base.subgroups.age_bins) != len(cfg.base.subgroups.age_labels) + 1:
        raise ValueError("subgroups.age_bins must have len(age_labels) + 1 entries.")

    unknown_variants = [v for v in cfg.models.variants if v not in _VALID_VARIANTS]
    if unknown_variants:
        raise ValueError(f"Unknown dataset variants: {unknown_variants}")
    if cfg.models.variants and cfg.models.variants[0] not in {"RAW", "CLEAN"}:
        raise ValueError("models.variants[0] must be a primary variant (RAW or CLEAN).")

    for target in cfg.conformal.coverage_targets:
        if not 0.0 < target < 1.0:
            raise ValueError(f"Coverage target must be in (0, 1), got {target}")
    for risk in cfg.conformal.selective_risk_targets:
        if not 0.0 < risk < 1.0:
            raise ValueError(f"Selective risk target must be in (0, 1), got {risk}")
    for coverage in cfg.conformal.selective_coverages:
        if not 0.0 < coverage <= 1.0:
            raise ValueError(
                f"Selective coverage target must be in (0, 1], got {coverage}"
            )
    if cfg.conformal.mondrian_min_group_size < 2:
        raise ValueError("mondrian.min_group_size must be >= 2.")

    if cfg.c3.monotonic_constraints.model not in cfg.models.models:
        raise ValueError(
            f"Monotonic model {cfg.c3.monotonic_constraints.model!r} "
            "not found in models.yaml."
        )


def load_benchmark_config(
    config_dir: str | Path = "configs",
    *,
    base_path: str | Path | None = None,
    thresholds_path: str | Path | None = None,
) -> BenchmarkConfig:
    """Load and validate all YAML configuration files under ``config_dir``."""
    root = Path(config_dir)
    raw_base = load_yaml(base_path or (root / "base.yaml"))
    raw_thresholds = load_yaml(thresholds_path or (root / "clean_thresholds.yaml"))
    raw_models = load_yaml(root / "models.yaml")
    raw_cal = load_yaml(root / "calibration.yaml")
    raw_conf = load_yaml(root / "conformal.yaml")
    raw_c3 = load_yaml(root / "c3_experiments.yaml")
    raw_pitfalls = load_yaml(root / "pitfalls.yaml")

    base_cfg = _parse_base_config(raw_base)
    thresholds_cfg = ThresholdsConfig(
        clean_primary=CleanThresholds.from_dict(raw_thresholds["clean_primary"]),
        sensitivity_variants=tuple(
            CleanThresholds.from_dict(v)
            for v in raw_thresholds.get("sensitivity_variants", [])
        ),
    )
    models_cfg = _parse_models_config(raw_models)

    cal_cfg = CalibrationConfig(
        methods=tuple(
            cast("CalibrationMethodName", str(m))
            for m in raw_cal["calibration_methods"]
        ),
        ece_n_bins=int(raw_cal["ece_n_bins"]),
        ece_strategy=cast("BinningStrategy", str(raw_cal["ece_strategy"])),
        reliability_n_bins=int(raw_cal["reliability_n_bins"]),
        target_ece_threshold=float(raw_cal["target_ece_threshold"]),
    )

    aps_raw = raw_conf["aps"]
    mondrian_raw = raw_conf["mondrian"]
    cross_raw = raw_conf["cross_check"]
    sel_raw = raw_conf["selective_prediction"]
    conf_cfg = ConformalConfig(
        coverage_targets=tuple(float(c) for c in raw_conf["coverage_targets"]),
        methods=tuple(
            cast("ConformalMethod", str(m)) for m in raw_conf["conformal_methods"]
        ),
        aps=APSConfig(
            randomized=bool(aps_raw["randomized"]),
            allow_empty=bool(aps_raw["allow_empty"]),
        ),
        mondrian_enabled=bool(mondrian_raw["enabled"]),
        mondrian_min_group_size=int(mondrian_raw.get("min_group_size", 50)),
        group_coverage_gap_target_pp=float(
            mondrian_raw["group_coverage_gap_target_pp"]
        ),
        cross_check_enabled=bool(cross_raw["enabled"]),
        cross_check_library=str(cross_raw["library"]),
        selective_risk_targets=tuple(float(r) for r in sel_raw["risk_targets"]),
        selective_coverages=tuple(
            float(c) for c in sel_raw.get("coverages", [0.5, 0.7, 0.8, 0.9, 1.0])
        ),
    )

    mono_raw = raw_c3["monotonic_constraints"]
    noise_raw = raw_c3["label_noise"]
    sig_raw = raw_c3["significance"]
    c3_cfg = C3ExperimentsConfig(
        monotonic_constraints=MonotonicConfig(
            enabled=bool(mono_raw["enabled"]),
            model=str(mono_raw["model"]),
            increasing=tuple(str(c) for c in mono_raw["increasing"]),
            decreasing=tuple(str(c) for c in mono_raw["decreasing"]),
        ),
        label_noise=LabelNoiseConfig(
            enabled=bool(noise_raw["enabled"]),
            method=str(noise_raw["method"]),
            action=cast("NoiseAction", str(noise_raw["action"])),
            downweight=float(noise_raw["downweight"]),
            oof_folds=int(noise_raw["oof_folds"]),
        ),
        significance=SignificanceConfig(
            alpha=float(sig_raw["alpha"]),
            n_bootstrap=int(sig_raw["n_bootstrap"]),
        ),
    )

    pitfalls_cfg = PitfallsConfig(
        reference_variant=cast("VariantName", str(raw_pitfalls["reference_variant"])),
        reference_feature_set=cast(
            "FeatureSetType", str(raw_pitfalls["reference_feature_set"])
        ),
        reference_model=str(raw_pitfalls["reference_model"]),
        pitfalls=tuple(str(p) for p in raw_pitfalls["pitfalls"]),
    )

    benchmark_cfg = BenchmarkConfig(
        base=base_cfg,
        thresholds=thresholds_cfg,
        models=models_cfg,
        calibration=cal_cfg,
        conformal=conf_cfg,
        c3=c3_cfg,
        pitfalls=pitfalls_cfg,
    )
    _validate_benchmark_config(benchmark_cfg)
    return benchmark_cfg
