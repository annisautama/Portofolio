"""Scaling options and the evaluation splits used throughout the project."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler, StandardScaler

from src import config


class SignedLogScaler(BaseEstimator, TransformerMixin):
    """``asinh`` (a signed log that keeps zero and negative values) followed by z-scoring.

    The steady-state resistance change ``dR`` spans five orders of magnitude while the transient features are O(1);
    asinh compresses the heavy right tail before standardisation.
    """

    def fit(self, X, y=None):
        self.scaler_ = StandardScaler().fit(np.arcsinh(np.asarray(X, dtype=float)))
        return self

    def transform(self, X):
        return self.scaler_.transform(np.arcsinh(np.asarray(X, dtype=float)))

    def inverse_transform(self, Z):
        return np.sinh(self.scaler_.inverse_transform(Z))


SCALERS = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "signed_log_standard": SignedLogScaler,
}
CHOSEN_SCALER = "signed_log_standard"   # selected in notebook 03 on reference-period cross-validation


def make_scaler(name: str = CHOSEN_SCALER):
    return SCALERS[name]()


def features(df: pd.DataFrame) -> np.ndarray:
    return df[config.FEATURE_NAMES].to_numpy(dtype=float)


def reference_mask(df: pd.DataFrame, batches=config.REFERENCE_BATCHES) -> np.ndarray:
    return df["batch"].isin(batches).to_numpy()


def per_batch_standardise(df: pd.DataFrame, X: np.ndarray) -> np.ndarray:
    """Label-free drift correction: z-score every batch with its own statistics (after asinh)."""
    A = np.arcsinh(X)
    out = np.empty_like(A)
    for b, idx in df.groupby("batch").indices.items():
        out[idx] = StandardScaler().fit_transform(A[idx])
    return out
