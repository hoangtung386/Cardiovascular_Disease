"""Domain-wide column schemas and clinical constants."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.core.types import FeatureSetType

DAYS_PER_YEAR: float = 365.25
ID_COL: str = "id"
TARGET_COL: str = "cardio"

ORIGINAL_COLUMNS: tuple[str, ...] = (
    "id",
    "age",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
    "cardio",
)

RAW_HASH_COLUMNS: tuple[str, ...] = (
    "age",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
)

RAW_FEATURE_COLUMNS: tuple[str, ...] = (
    "age_years",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
)

_ENGINEERED_EXTRA_COLUMNS: tuple[str, ...] = (
    "bmi",
    "map_bp",
    "pulse_pressure",
    "bp_ratio",
    "bp_stage",
    "metabolic_load",
)

ENGINEERED_FEATURE_COLUMNS: tuple[str, ...] = (
    *RAW_FEATURE_COLUMNS,
    *_ENGINEERED_EXTRA_COLUMNS,
)

_ENGINEERED_EXTENDED_EXTRA_COLUMNS: tuple[str, ...] = (
    "is_hypotensive",
    "risk_factor_count",
    "age_bmi",
)

ENGINEERED_EXTENDED_FEATURE_COLUMNS: tuple[str, ...] = (
    *ENGINEERED_FEATURE_COLUMNS,
    *_ENGINEERED_EXTENDED_EXTRA_COLUMNS,
)

FEATURE_SET_COLUMNS: dict[str, tuple[str, ...]] = {
    "raw_only": RAW_FEATURE_COLUMNS,
    "engineered": ENGINEERED_FEATURE_COLUMNS,
    "engineered_extended": ENGINEERED_EXTENDED_FEATURE_COLUMNS,
}

CONTINUOUS_RAW_COLUMNS: tuple[str, ...] = (
    "age_years",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
)

CONTINUOUS_ENGINEERED_COLUMNS: tuple[str, ...] = (
    *CONTINUOUS_RAW_COLUMNS,
    "bmi",
    "map_bp",
    "pulse_pressure",
    "bp_ratio",
    "metabolic_load",
)

CONTINUOUS_ENGINEERED_EXTENDED_COLUMNS: tuple[str, ...] = (
    *CONTINUOUS_ENGINEERED_COLUMNS,
    "risk_factor_count",
    "age_bmi",
)

CATEGORICAL_RAW_COLUMNS: tuple[str, ...] = ("gender", "cholesterol", "gluc")
CATEGORICAL_ENGINEERED_COLUMNS: tuple[str, ...] = (
    *CATEGORICAL_RAW_COLUMNS,
    "bp_stage",
)
CATEGORICAL_ENGINEERED_EXTENDED_COLUMNS: tuple[str, ...] = (
    *CATEGORICAL_ENGINEERED_COLUMNS,
    "is_hypotensive",
)
BINARY_COLUMNS: tuple[str, ...] = ("smoke", "alco", "active")

# Explicit category lists avoid OneHotEncoder unknown-category warnings on small folds.
CATEGORICAL_LEVELS: dict[str, tuple[int, ...]] = {
    "gender": (1, 2),
    "cholesterol": (1, 2, 3),
    "gluc": (1, 2, 3),
    "bp_stage": (0, 1, 2, 3, 4),
    "is_hypotensive": (0, 1),
}

#: Clinical direction used by monotonic GBDT and SHAP sanity checks.
#: ``+1`` = increasing risk, ``-1`` = decreasing risk, ``0`` = unconstrained.
MONOTONIC_CONSTRAINTS: dict[str, dict[str, int]] = {
    "engineered": {
        "age_years": 1,
        "ap_hi": 1,
        "ap_lo": 1,
        "bmi": 1,
        "cholesterol": 1,
        "gluc": 1,
        "map_bp": 1,
        "pulse_pressure": 1,
        "bp_stage": 1,
        "metabolic_load": 1,
        "smoke": 1,
        "active": -1,
        "gender": 0,
        "height": 0,
        "weight": 0,
        "alco": 0,
        "bp_ratio": 0,
    },
    "engineered_extended": {
        "age_years": 1,
        "ap_hi": 1,
        "ap_lo": 1,
        "bmi": 1,
        "cholesterol": 1,
        "gluc": 1,
        "map_bp": 1,
        "pulse_pressure": 1,
        "bp_stage": 1,
        "metabolic_load": 1,
        "smoke": 1,
        "active": -1,
        "gender": 0,
        "height": 0,
        "weight": 0,
        "alco": 0,
        "bp_ratio": 0,
        "is_hypotensive": 0,
        "risk_factor_count": 1,
        "age_bmi": 1,
    },
}

#: Feature families used for grouped SHAP importance (collinear BP terms share credit).
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "blood_pressure": (
        "ap_hi",
        "ap_lo",
        "map_bp",
        "pulse_pressure",
        "bp_ratio",
        "bp_stage",
        "is_hypotensive",
    ),
    "anthropometric": ("age_years", "height", "weight", "bmi", "age_bmi"),
    "metabolic": (
        "cholesterol",
        "gluc",
        "metabolic_load",
        "risk_factor_count",
    ),
    "behavioral": ("smoke", "alco", "active"),
    "demographic": ("gender",),
}

SUBGROUP_COLUMNS: tuple[str, ...] = ("sex", "age_band", "bp_group")


def feature_columns(feature_set: FeatureSetType) -> tuple[str, ...]:
    """Return the ordered output columns for a named feature set."""
    try:
        return FEATURE_SET_COLUMNS[feature_set]
    except KeyError as exc:
        raise ValueError(f"Unsupported feature_set={feature_set!r}") from exc


def continuous_columns(feature_set: FeatureSetType) -> tuple[str, ...]:
    """Return the continuous columns that require scaling for linear models."""
    lookup: dict[str, tuple[str, ...]] = {
        "raw_only": CONTINUOUS_RAW_COLUMNS,
        "engineered": CONTINUOUS_ENGINEERED_COLUMNS,
        "engineered_extended": CONTINUOUS_ENGINEERED_EXTENDED_COLUMNS,
    }
    return lookup[feature_set]


def categorical_columns(feature_set: FeatureSetType) -> tuple[str, ...]:
    """Return the categorical columns that require one-hot encoding."""
    lookup: dict[str, tuple[str, ...]] = {
        "raw_only": CATEGORICAL_RAW_COLUMNS,
        "engineered": CATEGORICAL_ENGINEERED_COLUMNS,
        "engineered_extended": CATEGORICAL_ENGINEERED_EXTENDED_COLUMNS,
    }
    return lookup[feature_set]


def monotonic_constraints_for(feature_set: FeatureSetType) -> tuple[int, ...]:
    """Return the monotone constraint vector aligned with ``feature_columns``.

    Raises ``ValueError`` if a feature in the set has no declared direction; this is
    deliberate fail-fast behaviour so an unconstrained feature can never silently
    weaken a monotonic ablation.
    """
    columns = feature_columns(feature_set)
    table = MONOTONIC_CONSTRAINTS[feature_set]
    missing = [col for col in columns if col not in table]
    if missing:
        raise ValueError(
            f"Missing monotonic direction for feature_set={feature_set!r}: {missing}"
        )
    return tuple(table[col] for col in columns)
