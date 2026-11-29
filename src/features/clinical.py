"""Row-wise clinical feature engineering (stateless and leakage-safe)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.core.constants import (
    DAYS_PER_YEAR,
    ENGINEERED_EXTENDED_FEATURE_COLUMNS,
    ENGINEERED_FEATURE_COLUMNS,
    FEATURE_SET_COLUMNS,
    RAW_FEATURE_COLUMNS,
)

if TYPE_CHECKING:
    from src.core.types import FeatureSetType

__all__ = [
    "ClinicalFeatureEngineer",
    "compute_bp_stage",
    "compute_hypotension_flag",
]


def compute_bp_stage(ap_hi: pd.Series, ap_lo: pd.Series) -> pd.Series:
    """Assign ACC/AHA blood pressure stage (0=Normal .. 4=Crisis) row-wise.

    Note: stage ``0`` also contains hypotension; combine with
    :func:`compute_hypotension_flag` when a separate low-BP stratum is required.
    """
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


def compute_hypotension_flag(ap_hi: pd.Series, ap_lo: pd.Series) -> pd.Series:
    """ACC/AHA hypotension: systolic < 90 mmHg or diastolic < 60 mmHg."""
    flag = (ap_hi < 90) | (ap_lo < 60)
    return flag.astype(np.int64).rename("is_hypotensive")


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

    def _with_age_years(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if "age_years" not in df.columns and "age" in df.columns:
            df["age_years"] = df["age"] / DAYS_PER_YEAR
        return df

    @staticmethod
    def _engineer_base(df: pd.DataFrame) -> pd.DataFrame:
        """Add the base engineered columns without changing ``df`` in place."""
        out = df.copy()
        height_m = np.clip(out["height"].to_numpy(dtype=float) / 100.0, 0.5, 2.6)
        out["bmi"] = out["weight"].to_numpy(dtype=float) / (height_m**2)
        out["map_bp"] = (out["ap_hi"] + 2.0 * out["ap_lo"]) / 3.0
        out["pulse_pressure"] = out["ap_hi"] - out["ap_lo"]
        safe_ap_lo = np.where(out["ap_lo"].abs() < 1.0, 1.0, out["ap_lo"])
        out["bp_ratio"] = out["ap_hi"] / safe_ap_lo
        out["bp_stage"] = compute_bp_stage(out["ap_hi"], out["ap_lo"])
        out["metabolic_load"] = (out["cholesterol"] - 1) + (out["gluc"] - 1)
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select raw features and optionally append row-wise clinical features."""
        if self.feature_set not in FEATURE_SET_COLUMNS:
            raise ValueError(f"Unsupported feature_set={self.feature_set!r}")

        df = self._with_age_years(X)
        if self.feature_set == "raw_only":
            return df.loc[:, list(RAW_FEATURE_COLUMNS)].copy()

        base = self._engineer_base(df)
        if self.feature_set == "engineered":
            return base.loc[:, list(ENGINEERED_FEATURE_COLUMNS)].copy()

        base["is_hypotensive"] = compute_hypotension_flag(
            df["ap_hi"], df["ap_lo"]
        ).to_numpy(dtype=np.int64)
        base["risk_factor_count"] = (
            df["smoke"].to_numpy(dtype=np.int64)
            + df["alco"].to_numpy(dtype=np.int64)
            + (df["cholesterol"].to_numpy(dtype=np.int64) > 1).astype(np.int64)
            + (df["gluc"].to_numpy(dtype=np.int64) > 1).astype(np.int64)
            + (df["active"].to_numpy(dtype=np.int64) == 0).astype(np.int64)
        )
        base["age_bmi"] = (
            df["age_years"].to_numpy(dtype=float) * base["bmi"].to_numpy(dtype=float)
        ) / 100.0
        return base.loc[:, list(ENGINEERED_EXTENDED_FEATURE_COLUMNS)].copy()

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return output feature names for sklearn Pipeline compatibility."""
        del input_features
        if self.feature_set not in FEATURE_SET_COLUMNS:
            raise ValueError(f"Unsupported feature_set={self.feature_set!r}")
        return np.asarray(FEATURE_SET_COLUMNS[self.feature_set], dtype=object)
