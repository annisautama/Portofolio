"""Label-free drift monitoring and drift geometry in a representation fitted on the reference period."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from src import config
from src.models import PCAReducer
from src.preprocessing import make_scaler


class DriftMonitor:
    """Scaler + PCA fitted on a reference window. For a new batch of *unlabelled* measurements it reports

    * ``reconstruction_ratio``: mean PCA reconstruction error relative to the reference (1 = no drift);
    * ``mean_shift``: mean absolute z-score of the feature means (0 = no drift).
    """

    def __init__(self, variance: float = 0.95, alarm_ratio: float | None = None):
        self.variance, self.alarm_ratio = variance, alarm_ratio

    def fit(self, X):
        self.scaler_ = make_scaler().fit(X)
        Z = self.scaler_.transform(X)
        self.pca_ = PCAReducer(self.variance).fit(Z)
        self.reference_error_ = float(self.pca_.reconstruction_error(Z).mean())
        return self

    def score(self, X) -> dict:
        Z = self.scaler_.transform(X)
        ratio = float(self.pca_.reconstruction_error(Z).mean() / self.reference_error_)
        out = {"n": len(X), "reconstruction_ratio": ratio, "mean_shift": float(np.abs(Z.mean(axis=0)).mean())}
        if self.alarm_ratio is not None:
            out["alarm"] = bool(ratio >= self.alarm_ratio)
        return out


def energy_distance(A, B, max_n: int = 600, seed: int = 0) -> float:
    """Energy distance between two samples (subsampled for speed); 0 when the distributions match."""
    rng = np.random.default_rng(seed)
    A = A[rng.choice(len(A), min(max_n, len(A)), replace=False)]
    B = B[rng.choice(len(B), min(max_n, len(B)), replace=False)]
    return float(2 * cdist(A, B).mean() - cdist(A, A).mean() - cdist(B, B).mean())


def batch_distance_matrix(R, batch) -> pd.DataFrame:
    bs = sorted(np.unique(batch))
    M = pd.DataFrame(0.0, index=bs, columns=bs)
    for i in bs:
        for j in bs:
            if i < j:
                M.loc[i, j] = M.loc[j, i] = energy_distance(R[batch == i], R[batch == j])
    return M


def class_centroids(R, y, batch) -> pd.DataFrame:
    df = pd.DataFrame(R[:, :2], columns=["c1", "c2"]).assign(gas=y, batch=batch)
    return df.groupby(["gas", "batch"]).mean().reset_index()


def centroid_drift(R, y, batch, reference=config.REFERENCE_BATCHES) -> pd.DataFrame:
    """Distance of every (gas, batch) centroid from the same gas's reference centroid, in units of the
    reference within-gas spread."""
    ref = np.isin(batch, reference)
    rows = []
    for g in np.unique(y):
        r = R[ref & (y == g)]
        if len(r) == 0:
            continue
        mu, spread = r.mean(axis=0), np.sqrt(((r - r.mean(axis=0)) ** 2).sum(axis=1).mean())
        for b in np.unique(batch[y == g]):
            c = R[(batch == b) & (y == g)].mean(axis=0)
            rows.append({"gas": g, "batch": b, "distance": float(np.linalg.norm(c - mu) / spread)})
    return pd.DataFrame(rows)
