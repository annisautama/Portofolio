"""Metrics for representation quality, clustering and downstream gas classification."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, balanced_accuracy_score, davies_bouldin_score,
                             f1_score, silhouette_score)
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config

# Inputs are expected on a common scale: z-scored features, PCA scores (a rotation of them), or nonlinear latents
# standardised with reference-period statistics (see ``standardise_latent``).
CLASSIFIERS = {
    "Logistic regression": lambda: LogisticRegression(max_iter=5000, C=1.0),
    "k-NN (k=5)": lambda: KNeighborsClassifier(n_neighbors=5),
    "RBF SVM": lambda: SVC(C=10.0, gamma="scale"),
}


def standardise_latent(R, fit_rows):
    """z-score a nonlinear latent (UMAP coordinates, autoencoder units) with statistics of ``fit_rows`` only.
    PCA scores are left as they are: they are already in the units of the z-scored inputs, and whitening them would
    blow up low-variance noise directions."""
    return StandardScaler().fit(R[fit_rows]).transform(R)


def classification_metrics(y_true, y_pred) -> dict:
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro"),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred)}


def _neighbours(X, k):
    return NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]


def neighbourhood_preservation(X_high, X_low, k: int = 10) -> float:
    """Mean share of each point's k nearest neighbours that are kept after reduction (0-1)."""
    a, b = _neighbours(X_high, k), _neighbours(X_low, k)
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(a))]))


def trustworthiness_continuity(X_high, X_low, k: int = 10) -> tuple[float, float]:
    """Venna & Kaski trustworthiness (no false neighbours) and continuity (no lost neighbours)."""
    from sklearn.manifold import trustworthiness
    t = trustworthiness(X_high, X_low, n_neighbors=k)
    c = trustworthiness(X_low, X_high, n_neighbors=k)
    return float(t), float(c)


def cluster_scores(R, labels_true: dict, k: int, random_state: int = config.RANDOM_STATE) -> dict:
    km = KMeans(k, n_init=10, random_state=random_state).fit(R)
    out = {"silhouette": silhouette_score(R, km.labels_, sample_size=min(5000, len(R)), random_state=random_state),
           "davies_bouldin": davies_bouldin_score(R, km.labels_)}
    for name, y in labels_true.items():
        out[f"ari_{name}"] = adjusted_rand_score(y, km.labels_)
    return out


def temporal_scores(model_factory, R, y, batch, train_batches=config.REFERENCE_BATCHES,
                    test_batches=config.DEPLOYMENT_BATCHES) -> pd.DataFrame:
    """Fit on the reference batches, score each later batch separately (macro F1 etc.)."""
    tr = np.isin(batch, train_batches)
    m = model_factory().fit(R[tr], y[tr])
    rows = []
    for b in test_batches:
        s = batch == b
        rows.append({"batch": b, "n": int(s.sum()), **classification_metrics(y[s], m.predict(R[s]))})
    return pd.DataFrame(rows)


def label_budget_recalibration(R, y, batch, n_per_class: int, model_factory=CLASSIFIERS["Logistic regression"],
                               base_batches=config.REFERENCE_BATCHES, test_batches=config.DEPLOYMENT_BATCHES,
                               seed: int = 0) -> pd.DataFrame:
    """Reference data + ``n_per_class`` freshly labelled samples per gas from the new batch; score the rest."""
    rng = np.random.default_rng(seed)
    base = np.where(np.isin(batch, base_batches))[0]
    rows = []
    for b in test_batches:
        pick = []
        for g in np.unique(y[batch == b]):
            ii = np.where((batch == b) & (y == g))[0]
            pick += list(rng.choice(ii, min(n_per_class, len(ii) - 1), replace=False)) if n_per_class else []
        test = np.setdiff1d(np.where(batch == b)[0], pick)
        m = model_factory().fit(R[np.r_[base, np.array(pick, dtype=int)]], y[np.r_[base, np.array(pick, dtype=int)]])
        rows.append({"batch": b, "n_labels": len(pick), **classification_metrics(y[test], m.predict(R[test]))})
    return pd.DataFrame(rows)
