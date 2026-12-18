"""Reusable preprocessing: model features are the only columns that enter."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config as C


def build_preprocessor() -> ColumnTransformer:
    """Impute and scale numerics (log1p for skewed ones); one-hot categoricals.

    Unknown categories at scoring time encode as all zeros instead of failing.
    Output is a DataFrame whose columns keep readable names for SHAP.
    """
    plain = [c for c in C.NUMERIC_FEATURES if c not in C.LOG_FEATURES]
    log_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(
        [
            ("log", log_pipeline, C.LOG_FEATURES),
            ("numeric", numeric_pipeline, plain),
            ("categorical", categorical_pipeline, C.CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the model features, in schema order."""
    return df[C.FEATURES]


def feature_to_source(transformed_names: list[str]) -> dict[str, str]:
    """Map each transformed column back to the original feature it came from."""
    mapping = {}
    for name in transformed_names:
        if name in C.FEATURES:
            mapping[name] = name
            continue
        source = next((c for c in C.CATEGORICAL_FEATURES if name.startswith(c + "_")), None)
        if source is None:
            raise ValueError(f"Cannot map transformed column {name!r} to a feature")
        mapping[name] = source
    return mapping
