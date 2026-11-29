"""Frozen configuration dataclasses for the CVD benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from src.core.types import (
        BinningStrategy,
        CalibrationMethodName,
        ConformalMethod,
        FeatureSetType,
        ModelFamily,
        NoiseAction,
        VariantName,
    )


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level project identity and primary seed."""

    name: str
    random_seed: int


@dataclass(frozen=True)
class DataConfig:
    """Dataset path discovery and CSV schema settings."""

    candidate_paths: tuple[str, ...]
    kaggle_glob: str
    delimiter: str
    expected_columns: tuple[str, ...]
    target_col: str
    id_col: str


@dataclass(frozen=True)
class SplitConfig:
    """Holdout, repeated CV, and calibration split parameters."""

    test_size: float
    n_folds: int
    seeds: tuple[int, ...]
    cal_fraction_within_train: float
    manifest_path: Path


@dataclass(frozen=True)
class SubgroupConfig:
    """Subgroup stratification boundaries and column names."""

    age_bins: tuple[float, ...]
    age_labels: tuple[str, ...]
    group_columns: tuple[str, ...]


@dataclass(frozen=True)
class OutputsConfig:
    """Directory and file destinations for every benchmark phase."""

    p0_dir: Path
    p1_dir: Path
    p2_dir: Path
    p3_dir: Path
    p4_dir: Path
    p5_dir: Path
    p6_dir: Path
    p7_dir: Path
    p8_dir: Path
    figures_dir: Path
    figures_p0_dir: Path
    data_card_path: Path
    model_card_path: Path


@dataclass(frozen=True)
class BaseConfig:
    """Parsed contents of ``configs/base.yaml``."""

    project: ProjectConfig
    data: DataConfig
    splits: SplitConfig
    subgroups: SubgroupConfig
    outputs: OutputsConfig


@dataclass(frozen=True)
class CleanThresholds:
    """Physiological plausibility bounds defining a CLEAN dataset variant."""

    name: str = "CLEAN"
    description: str = "Strict physiological plausibility filter (pure exclusion)"
    ap_hi_min: int = 70
    ap_hi_max: int = 240
    ap_lo_min: int = 40
    ap_lo_max: int = 150
    require_ap_hi_gt_ap_lo: bool = True
    min_pulse_pressure: int = 10
    height_min: int = 120
    height_max: int = 220
    weight_min: float = 30.0
    weight_max: float = 200.0
    apply_conservative_repair: bool = False

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> CleanThresholds:
        """Instantiate CleanThresholds from a YAML dictionary."""
        return cls(
            name=str(cfg.get("name", "CLEAN")),
            description=str(cfg.get("description", "")),
            ap_hi_min=int(cfg.get("ap_hi_min", 70)),
            ap_hi_max=int(cfg.get("ap_hi_max", 240)),
            ap_lo_min=int(cfg.get("ap_lo_min", 40)),
            ap_lo_max=int(cfg.get("ap_lo_max", 150)),
            require_ap_hi_gt_ap_lo=bool(cfg.get("require_ap_hi_gt_ap_lo", True)),
            min_pulse_pressure=int(cfg.get("min_pulse_pressure", 10)),
            height_min=int(cfg.get("height_min", 120)),
            height_max=int(cfg.get("height_max", 220)),
            weight_min=float(cfg.get("weight_min", 30.0)),
            weight_max=float(cfg.get("weight_max", 200.0)),
            apply_conservative_repair=bool(cfg.get("apply_conservative_repair", False)),
        )


@dataclass(frozen=True)
class ThresholdsConfig:
    """Primary CLEAN bounds plus threshold sensitivity variants."""

    clean_primary: CleanThresholds
    sensitivity_variants: tuple[CleanThresholds, ...]


@dataclass(frozen=True)
class ModelSpec:
    """Model registry entry with enable flag and preprocessing family."""

    name: str
    enabled: bool
    family: ModelFamily


@dataclass(frozen=True)
class TuningConfig:
    """Shared Optuna inner-CV tuning budget."""

    n_trials: int
    inner_folds: int
    inner_seeds: tuple[int, ...]
    metric: str
    direction: str


@dataclass(frozen=True)
class ModelsConfig:
    """Parsed contents of ``configs/models.yaml``."""

    variants: tuple[VariantName, ...]
    feature_sets: tuple[FeatureSetType, ...]
    models: dict[str, ModelSpec]
    tuning: TuningConfig

    def enabled_model_names(self) -> list[str]:
        """Return enabled model names in config declaration order."""
        return [name for name, spec in self.models.items() if spec.enabled]


@dataclass(frozen=True)
class CalibrationConfig:
    """Parsed contents of ``configs/calibration.yaml``."""

    methods: tuple[CalibrationMethodName, ...]
    ece_n_bins: int
    ece_strategy: BinningStrategy
    reliability_n_bins: int
    target_ece_threshold: float


@dataclass(frozen=True)
class APSConfig:
    """Adaptive Prediction Sets behavior flags."""

    randomized: bool
    allow_empty: bool


@dataclass(frozen=True)
class ConformalConfig:
    """Parsed contents of ``configs/conformal.yaml``."""

    coverage_targets: tuple[float, ...]
    methods: tuple[ConformalMethod, ...]
    aps: APSConfig
    mondrian_enabled: bool
    group_coverage_gap_target_pp: float
    cross_check_enabled: bool
    cross_check_library: str
    selective_risk_targets: tuple[float, ...]


@dataclass(frozen=True)
class MonotonicConfig:
    """C3-A monotonic GBDT constraint specification."""

    enabled: bool
    model: str
    increasing: tuple[str, ...]
    decreasing: tuple[str, ...]


@dataclass(frozen=True)
class LabelNoiseConfig:
    """C3-B confident learning configuration."""

    enabled: bool
    method: str
    action: NoiseAction
    downweight: float
    oof_folds: int


@dataclass(frozen=True)
class SignificanceConfig:
    """Statistical comparison settings for P5."""

    alpha: float
    n_bootstrap: int


@dataclass(frozen=True)
class C3ExperimentsConfig:
    """Parsed contents of ``configs/c3_experiments.yaml``."""

    monotonic_constraints: MonotonicConfig
    label_noise: LabelNoiseConfig
    significance: SignificanceConfig


@dataclass(frozen=True)
class PitfallsConfig:
    """Parsed contents of ``configs/pitfalls.yaml``."""

    reference_variant: VariantName
    reference_feature_set: FeatureSetType
    reference_model: str
    pitfalls: tuple[str, ...]


@dataclass(frozen=True)
class BenchmarkConfig:
    """Validated aggregate configuration across all YAML files."""

    base: BaseConfig
    thresholds: ThresholdsConfig
    models: ModelsConfig
    calibration: CalibrationConfig
    conformal: ConformalConfig
    c3: C3ExperimentsConfig
    pitfalls: PitfallsConfig

    def to_hashable_dict(self) -> dict[str, Any]:
        """Convert config tree to a JSON-serializable dictionary for hashing."""
        return asdict(self)
