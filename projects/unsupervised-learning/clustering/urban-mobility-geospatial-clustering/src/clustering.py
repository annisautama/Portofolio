"""Feature scaling, candidate clustering algorithms and the final archetype model."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src import config
from src.features import FEATURES


# ----------------------------------------------------------------------------------------------------- preparation
@dataclass
class Preprocessor:
    """Clip each feature to its 1st-99th percentile, then standardise.

    Clipping stops three airport zones from defining the scale of every feature. Bounds are learned once on the
    analysis year and re-used when new months are scored.
    """
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    lower: pd.Series | None = None
    upper: pd.Series | None = None
    scaler: StandardScaler | None = None

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        x = df[self.features]
        self.lower, self.upper = x.quantile(0.01), x.quantile(0.99)
        self.scaler = StandardScaler().fit(x.clip(self.lower, self.upper, axis=1))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(df[self.features].clip(self.lower, self.upper, axis=1))

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


def connectivity_matrix(zones: pd.Index, adjacency: pd.DataFrame) -> csr_matrix:
    """Sparse zone adjacency restricted to ``zones`` (for spatially constrained clustering)."""
    pos = {z: i for i, z in enumerate(zones)}
    a = adjacency[adjacency["zone_a"].isin(pos) & adjacency["zone_b"].isin(pos)]
    i, j = a["zone_a"].map(pos).values, a["zone_b"].map(pos).values
    n = len(zones)
    m = csr_matrix((np.ones(2 * len(a)), (np.r_[i, j], np.r_[j, i])), shape=(n, n))
    return m + csr_matrix(np.eye(n))


# ------------------------------------------------------------------------------------------------------ algorithms
def fit_labels(name: str, X: np.ndarray, k: int | None = None, connectivity=None, **kw) -> np.ndarray:
    rs = config.RANDOM_STATE
    if name == "K-Means":
        return KMeans(k, n_init=50, random_state=rs).fit_predict(X)
    if name == "Ward":
        return AgglomerativeClustering(k, linkage="ward").fit_predict(X)
    if name == "GMM":
        return GaussianMixture(k, covariance_type="diag", n_init=10, random_state=rs).fit(X).predict(X)
    if name == "Spatial Ward":
        return AgglomerativeClustering(k, linkage="ward", connectivity=connectivity).fit_predict(X)
    if name == "DBSCAN":
        return DBSCAN(eps=kw["eps"], min_samples=kw.get("min_samples", 5)).fit_predict(X)
    if name == "HDBSCAN":
        return HDBSCAN(min_cluster_size=kw["min_cluster_size"], min_samples=kw.get("min_samples")).fit_predict(X)
    raise ValueError(name)


def internal_metrics(X: np.ndarray, labels: np.ndarray) -> dict:
    """Silhouette, Davies-Bouldin and Calinski-Harabasz on non-noise points, plus size information."""
    mask = labels >= 0
    k = len(set(labels[mask]))
    sizes = pd.Series(labels[mask]).value_counts()
    out = {"n_clusters": k, "noise_pct": 100 * (1 - mask.mean()),
           "smallest_cluster": int(sizes.min()) if k else 0, "largest_cluster_pct": 100 * sizes.max() / len(labels) if k else 0}
    if 2 <= k < mask.sum():
        out.update(silhouette=silhouette_score(X[mask], labels[mask]),
                   davies_bouldin=davies_bouldin_score(X[mask], labels[mask]),
                   calinski_harabasz=calinski_harabasz_score(X[mask], labels[mask]))
    else:
        out.update(silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)
    return out


def centroids(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.vstack([X[labels == c].mean(axis=0) for c in sorted(set(labels)) if c >= 0])


def assign_nearest(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return ((X[:, None, :] - centers[None, :, :]) ** 2).sum(-1).argmin(1)


def pca_2d(X: np.ndarray) -> tuple[np.ndarray, PCA]:
    p = PCA(2, random_state=config.RANDOM_STATE).fit(X)
    return p.transform(X), p


# ------------------------------------------------------------------------------------------------------ final model
@dataclass
class ArchetypeModel:
    """Everything needed to assign a zone-period to an archetype: preprocessing, centroids and names."""
    preprocessor: Preprocessor
    centers: np.ndarray
    names: dict[int, str]
    algorithm: str
    k: int
    fitted_on: list[str]

    def predict(self, features: pd.DataFrame) -> pd.Series:
        X = self.preprocessor.transform(features)
        return pd.Series(assign_nearest(X, self.centers), index=features.index, name="cluster")

    def predict_named(self, features: pd.DataFrame) -> pd.Series:
        return self.predict(features).map(self.names).rename("archetype")

    def distance_to_center(self, features: pd.DataFrame) -> pd.Series:
        X = self.preprocessor.transform(features)
        d = np.sqrt(((X[:, None, :] - self.centers[None]) ** 2).sum(-1))
        return pd.Series(d.min(1), index=features.index, name="distance")
