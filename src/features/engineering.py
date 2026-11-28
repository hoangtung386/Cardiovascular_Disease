"""Deterministic row-wise clinical features and fold-safe preprocessing."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

ENGINEERED_EXTRA_COLUMNS: tuple[str, ...] = (
    "bmi",
    "map_bp",
    "pulse_pressure",
    "bp_ratio",
    "bp_stage",
    "metabolic_load",
)

ENGINEERED_FEATURE_COLUMNS: tuple[str, ...] = (
    *RAW_FEATURE_COLUMNS,
    *ENGINEERED_EXTRA_COLUMNS,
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
CATEGORICAL_ENGINEERED_COLUMNS: tuple[str, ...] = (*CATEGORICAL_RAW_COLUMNS, "bp_stage")
BINARY_COLUMNS: tuple[str, ...] = ("smoke", "alco", "active")

FeatureSetType = Literal["raw_only", "engineered"]


def compute_bp_stage(ap_hi: pd.Series, ap_lo: pd.Series) -> pd.Series:
    """Assign ACC/AHA blood pressure stage (0=Normal .. 4=Crisis) row-wise."""
    stage = np.zeros(len(ap_hi), dtype=np.int64)
    elevated = (ap_hi >= 120) & (ap_hi < 130) & (ap_lo < 80)
    stage_1 = ((ap_hi >= 130) & (ap_hi < 140)) | ((ap_lo >= 80) & (ap_lo < 90))
    stage_2 = (ap_hi >= 140) | (ap_lo >= 90)
    crisis = (ap_hi > 180) | (ap_lo > 120)

    stage = np.where(elevated, 1, stage)
    stage = np.where(stage_1, 2, stage)
    stage = np.where(stage_2, 3, stage)
    stage = np.where(crisis, 4, stage)
    return pd.Series(stage, index=ap_hi.index, name="bp_stage")


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless row-wise clinical feature transformer compatible with sklearn."""

    def __init__(self, feature_set: FeatureSetType = "engineered") -> None:
        self.feature_set = feature_set

    def fit(
        self, X: pd.DataFrame, y: pd.Series | None = None
    ) -> ClinicalFeatureEngineer:
        """No-op fit; all engineered features are purely row-wise."""
        del X, y
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select raw features and optionally append row-wise clinical features."""
        df = X.copy()
        if "age_years" not in df.columns and "age" in df.columns:
            df["age_years"] = df["age"] / 365.25

        if self.feature_set == "raw_only":
            return df.loc[:, list(RAW_FEATURE_COLUMNS)].copy()

        if self.feature_set == "engineered":
            height_m = np.clip(df["height"].to_numpy(dtype=float) / 100.0, 0.5, 2.6)
            df["bmi"] = df["weight"].to_numpy(dtype=float) / (height_m**2)
            df["map_bp"] = (df["ap_hi"] + 2.0 * df["ap_lo"]) / 3.0
            df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]
            safe_ap_lo = np.where(df["ap_lo"].abs() < 1.0, 1.0, df["ap_lo"])
            df["bp_ratio"] = df["ap_hi"] / safe_ap_lo
            df["bp_stage"] = compute_bp_stage(df["ap_hi"], df["ap_lo"])
            df["metabolic_load"] = (df["cholesterol"] - 1) + (df["gluc"] - 1)
            return df.loc[:, list(ENGINEERED_FEATURE_COLUMNS)].copy()

        raise ValueError(f"Unsupported feature_set={self.feature_set!r}")


def build_preprocessing_pipeline(
    feature_set: FeatureSetType = "engineered",
    *,
    scale_numeric: bool = True,
    one_hot_categorical: bool = True,
) -> Pipeline:
    """Build a fold-safe sklearn Pipeline with row-wise features and column scaling."""
    engineer = ClinicalFeatureEngineer(feature_set=feature_set)

    continuous_cols = (
        list(CONTINUOUS_ENGINEERED_COLUMNS)
        if feature_set == "engineered"
        else list(CONTINUOUS_RAW_COLUMNS)
    )
    categorical_cols = (
        list(CATEGORICAL_ENGINEERED_COLUMNS)
        if feature_set == "engineered"
        else list(CATEGORICAL_RAW_COLUMNS)
    )

    transformers: list[tuple[str, object, list[str]]] = []
    if scale_numeric:
        transformers.append(("num", StandardScaler(), continuous_cols))
    else:
        transformers.append(("num", "passthrough", continuous_cols))

    if one_hot_categorical:
        transformers.append(
            (
                "cat",
                OneHotEncoder(
                    drop="if_binary", handle_unknown="ignore", sparse_output=False
                ),
                categorical_cols,
            )
        )
    else:
        transformers.append(("cat", "passthrough", categorical_cols))

    transformers.append(("bin", "passthrough", list(BINARY_COLUMNS)))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(steps=[("engineer", engineer), ("preprocess", preprocessor)])


def assign_subgroup_labels(
    df: pd.DataFrame,
    *,
    age_bins: tuple[float, ...] = (0.0, 45.0, 55.0, 120.0),
    age_labels: tuple[str, ...] = ("<45", "45-54", "55+"),
) -> pd.DataFrame:
    """Derive subgroup metadata columns (sex, age_band, bp_group) for evaluation."""
    working = df.copy()
    if "age_years" not in working.columns:
        working["age_years"] = working["age"] / 365.25

    bp_stage = compute_bp_stage(working["ap_hi"], working["ap_lo"])
    bp_group = np.where(
        bp_stage <= 1,
        "Normotensive/Elevated",
        np.where(bp_stage == 2, "Stage1", "Stage2+"),
    )
    age_band = pd.cut(
        working["age_years"],
        bins=list(age_bins),
        labels=list(age_labels),
        right=False,
    ).astype(str)

    return pd.DataFrame(
        {
            "sex": (
                working["gender"]
                .map({1: "gender_1_F", 2: "gender_2_M"})
                .fillna("unknown")
            ),
            "age_band": age_band,
            "bp_group": bp_group,
        },
        index=working.index,
    )
