"""Fold-safe sklearn preprocessing pipelines for linear and tree model families."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from src.core.constants import (
    BINARY_COLUMNS,
    CATEGORICAL_LEVELS,
    categorical_columns,
    continuous_columns,
)
from src.features.clinical import ClinicalFeatureEngineer

if TYPE_CHECKING:
    from src.core.types import FeatureSetType, ModelFamily

__all__ = ["build_preprocessing_pipeline"]


def build_preprocessing_pipeline(
    feature_set: FeatureSetType = "engineered",
    *,
    model_family: ModelFamily = "linear",
    scale_numeric: bool | None = None,
    one_hot_categorical: bool | None = None,
    scaler: Literal["standard", "robust", "none"] = "standard",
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
    continuous_cols = list(continuous_columns(feature_set))
    categorical_cols = list(categorical_columns(feature_set))

    transformers: list[tuple[str, object, list[str]]] = []
    if use_scaling:
        if scaler == "standard":
            num_step: object = StandardScaler()
        elif scaler == "robust":
            num_step = RobustScaler(quantile_range=(5.0, 95.0))
        elif scaler == "none":
            num_step = "passthrough"
        else:
            raise ValueError(f"Unsupported scaler={scaler!r}")
        transformers.append(("num", num_step, continuous_cols))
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
