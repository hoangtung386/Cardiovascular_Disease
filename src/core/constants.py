"""Domain-wide column schemas and clinical constants."""

from __future__ import annotations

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

CATEGORICAL_RAW_COLUMNS: tuple[str, ...] = ("gender", "cholesterol", "gluc")
CATEGORICAL_ENGINEERED_COLUMNS: tuple[str, ...] = (
    *CATEGORICAL_RAW_COLUMNS,
    "bp_stage",
)
BINARY_COLUMNS: tuple[str, ...] = ("smoke", "alco", "active")

# Explicit category lists avoid OneHotEncoder unknown-category warnings on small folds.
CATEGORICAL_LEVELS: dict[str, tuple[int, ...]] = {
    "gender": (1, 2),
    "cholesterol": (1, 2, 3),
    "gluc": (1, 2, 3),
    "bp_stage": (0, 1, 2, 3, 4),
}

SUBGROUP_COLUMNS: tuple[str, ...] = ("sex", "age_band", "bp_group")
