"""Deterministic row-wise clinical features and fold-safe preprocessing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.core.constants import (
    BINARY_COLUMNS,
    CATEGORICAL_ENGINEERED_COLUMNS,
    CATEGORICAL_LEVELS,
    CATEGORICAL_RAW_COLUMNS,
    CONTINUOUS_ENGINEERED_COLUMNS,
    CONTINUOUS_RAW_COLUMNS,
    DAYS_PER_YEAR,
    ENGINEERED_FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
)

if TYPE_CHECKING:
    from src.core.types import FeatureSetType, ModelFamily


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
            df["age_years"] = df["age"] / DAYS_PER_YEAR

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

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return output feature names for sklearn Pipeline compatibility."""
        del input_features
        cols = (
            ENGINEERED_FEATURE_COLUMNS
            if self.feature_set == "engineered"
            else RAW_FEATURE_COLUMNS
        )
        return np.asarray(cols, dtype=object)


def build_preprocessing_pipeline(
    feature_set: FeatureSetType = "engineered",
    *,
    model_family: ModelFamily = "linear",
    scale_numeric: bool | None = None,
    one_hot_categorical: bool | None = None,
) -> Pipeline:
    """Build a fold-safe sklearn Pipeline tailored to linear or tree models.

    ``model_family="linear"`` scales continuous columns and one-hot encodes
    categoricals with fixed clinical category levels (zero unknown-category
    warnings). ``model_family="tree"`` passes all continuous and ordinal columns
    through unchanged so column names (``cholesterol``, ``gluc``, ``bp_stage``)
    remain aligned 1-to-1 with monotonic GBDT constraints and SHAP attribution.
    """
    use_scaling = (model_family == "linear") if scale_numeric is None else scale_numeric
    use_ohe = (
        (model_family == "linear")
        if one_hot_categorical is None
        else one_hot_categorical
    )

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
    if use_scaling:
        transformers.append(("num", StandardScaler(), continuous_cols))
    else:
        transformers.append(("num", "passthrough", continuous_cols))

    if use_ohe:
        categories = [list(CATEGORICAL_LEVELS[col]) for col in categorical_cols]
        transformers.append(
            (
                "cat",
                OneHotEncoder(
                    categories=categories,
                    handle_unknown="ignore",
                    sparse_output=False,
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
