"""Cluster validation beyond a single internal metric: stability and spatial coherence."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src import config
from src.clustering import assign_nearest, centroids, fit_labels


def bootstrap_stability(X: np.ndarray, name: str, k: int, n_boot: int = 50, seed: int = config.RANDOM_STATE,
                        **kw) -> np.ndarray:
    """Refit on bootstrap resamples of zones, assign every zone to the nearest resampled centroid, and compare
    with the full-data solution (adjusted Rand index). 1 = identical partition, 0 = chance agreement."""
    rng = np.random.default_rng(seed)
    ref = fit_labels(name, X, k, **kw)
    scores = []
    for _ in range(n_boot):
        idx = rng.choice(len(X), len(X), replace=True)
        lab = fit_labels(name, X[idx], k, **kw)
        if len(set(lab)) < 2:
            continue
        scores.append(adjusted_rand_score(ref, assign_nearest(X, centroids(X[idx], lab))))
    return np.array(scores)


def temporal_agreement(labels_a: pd.Series, labels_b: pd.Series) -> float:
    """ARI between two partitions of the same zones (e.g. fitted on H1 and on H2 independently)."""
    common = labels_a.index.intersection(labels_b.index)
    return adjusted_rand_score(labels_a[common], labels_b[common])


def join_count(labels: pd.Series, adjacency: pd.DataFrame, n_perm: int = 999, seed: int = config.RANDOM_STATE) -> dict:
    """Share of neighbouring zone pairs that fall in the same cluster, against a permutation null.

    Coordinates are not model inputs, so a share far above the null means behaviourally similar zones really sit
    next to each other (spatial structure the model discovered, not one it was given).
    """
    a = adjacency[adjacency["zone_a"].isin(labels.index) & adjacency["zone_b"].isin(labels.index)]
    la, lb = labels.reindex(a["zone_a"]).values, labels.reindex(a["zone_b"]).values
    observed = float((la == lb).mean())
    rng = np.random.default_rng(seed)
    pos = {z: i for i, z in enumerate(labels.index)}
    ia, ib = a["zone_a"].map(pos).values, a["zone_b"].map(pos).values
    vals = labels.values
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(vals)
        null[i] = (p[ia] == p[ib]).mean()
    return {"same_cluster_neighbours_pct": 100 * observed, "null_mean_pct": 100 * null.mean(),
            "lift": observed / null.mean(), "z": (observed - null.mean()) / null.std(),
            "p_value": (1 + (null >= observed).sum()) / (n_perm + 1), "pairs": len(a)}
