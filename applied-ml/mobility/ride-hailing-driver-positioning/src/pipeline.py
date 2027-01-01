"""End-to-end pipeline: features -> model comparison -> selection -> final archetype model.

Run:  python -m src.pipeline
"""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd

from src import config
from src.clustering import (ArchetypeModel, Preprocessor, centroids, connectivity_matrix, fit_labels,
                            internal_metrics)
from src.data_loader import load_adjacency
from src.features import FEATURES, build_zone_features
from src.preprocessing import load
from src.profiling import centroid_profile, name_clusters
from src.validation import bootstrap_stability, join_count

warnings.filterwarnings("ignore")

K_RANGE = range(2, 11)
PARTITION_MODELS = ["K-Means", "Ward", "GMM", "Spatial Ward"]
DENSITY_GRID = [("DBSCAN", {"eps": e}) for e in (1.5, 2.0, 2.5, 3.0)] + \
               [("HDBSCAN", {"min_cluster_size": m}) for m in (5, 10, 15, 20)]

# Selection rule, fixed before looking at cluster profiles:
#   reproducible  : mean bootstrap ARI >= 0.75 and 10th percentile >= 0.70
#   usable        : no cluster smaller than 10 zones, at least 3 clusters, no noise label
#   most granular : among the survivors, the largest k (ties: higher silhouette)
MIN_ARI, MIN_ARI_P10, MIN_SIZE, MIN_K = 0.75, 0.70, 10, 3


def load_features(months=None) -> pd.DataFrame:
    return build_zone_features(load("zone_hour"), load("od_month"), months)


def compare_models(features: pd.DataFrame, n_boot: int = 100, n_perm: int = 499) -> pd.DataFrame:
    e = features[features["eligible"]]
    X = Preprocessor().fit_transform(e)
    adj = load_adjacency()
    conn = connectivity_matrix(e.index, adj)
    rows = []
    for name in PARTITION_MODELS:
        for k in K_RANGE:
            lab = fit_labels(name, X, k, connectivity=conn)
            row = {"model": name, "k": k, "params": f"k={k}", **internal_metrics(X, lab)}
            if name != "Spatial Ward":           # bootstrap needs a model that can assign zones without a map
                st = bootstrap_stability(X, name, k, n_boot=n_boot)
                row.update(stability_ari=st.mean(), stability_ari_p10=np.percentile(st, 10))
            jc = join_count(pd.Series(lab, e.index), adj, n_perm=n_perm)
            row.update(spatial_lift=jc["lift"], same_cluster_neighbours_pct=jc["same_cluster_neighbours_pct"])
            rows.append(row)
    for name, kw in DENSITY_GRID:
        lab = fit_labels(name, X, **kw)
        m = internal_metrics(X, lab)
        rows.append({"model": name, "k": m["n_clusters"], "params": ", ".join(f"{a}={b}" for a, b in kw.items()), **m})
    return pd.DataFrame(rows)


def select(table: pd.DataFrame) -> pd.Series:
    ok = table[(table["stability_ari"] >= MIN_ARI) & (table["stability_ari_p10"] >= MIN_ARI_P10)
               & (table["smallest_cluster"] >= MIN_SIZE) & (table["k"] >= MIN_K) & (table["noise_pct"] == 0)]
    if ok.empty:
        raise RuntimeError("no candidate passes the selection rule")
    return ok.sort_values(["k", "silhouette"], ascending=False).iloc[0]


def fit_final(features: pd.DataFrame, algorithm: str, k: int, months=None) -> tuple[ArchetypeModel, pd.Series]:
    e = features[features["eligible"]]
    pre = Preprocessor()
    X = pre.fit_transform(e)
    labels = fit_labels(algorithm, X, k)
    names = name_clusters(centroid_profile(X, labels))
    model = ArchetypeModel(pre, centroids(X, labels), names, algorithm, k, list(months or config.ANALYSIS_MONTHS))
    return model, pd.Series(labels, index=e.index).map(names).rename("archetype")


def zone_table(features: pd.DataFrame, archetype: pd.Series) -> pd.DataFrame:
    t = features[["borough", "zone_name", "daily_trips", *FEATURES]].join(archetype)
    t["night_share_pct"] = 100 * t["night_share"]
    t["airport_share_pct"] = 100 * t["airport_share"]
    return t


def save(model: ArchetypeModel, table: pd.DataFrame) -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODELS_DIR / "archetype_model.joblib")
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(config.TABLES_DIR / "zone_archetypes.csv")


def load_model() -> ArchetypeModel:
    return joblib.load(config.MODELS_DIR / "archetype_model.joblib")


def main() -> None:
    feats = load_features()
    table = compare_models(feats)
    table.round(4).to_csv(config.TABLES_DIR / "model_comparison.csv", index=False)
    best = select(table)
    model, arche = fit_final(feats, best["model"], int(best["k"]))
    save(model, zone_table(feats, arche))
    print(json.dumps({"selected": best["model"], "k": int(best["k"]), "names": model.names}, indent=2))


if __name__ == "__main__":
    main()
