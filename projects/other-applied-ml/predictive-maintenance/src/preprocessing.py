"""Train/test split and the column transformer used inside every model pipeline."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features import add_engineered_features


def prepare_xy(df: pd.DataFrame, features=None):
    """Engineer features and return (X, y) without IDs or leaky failure-mode flags."""
    features = features or config.MODEL_FEATURES
    data = add_engineered_features(df)
    return data[features].copy(), data[config.TARGET].astype(int).copy()


def split(X, y):
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )


def build_preprocessor(numeric_features=None, categorical_features=None) -> ColumnTransformer:
    numeric_features = numeric_features if numeric_features is not None else config.NUMERIC_FEATURES
    categorical_features = (
        categorical_features if categorical_features is not None else config.CATEGORICAL_FEATURES
    )
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ],
        verbose_feature_names_out=False,
    )
