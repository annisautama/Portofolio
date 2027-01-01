import numpy as np
import pandas as pd

from src.clustering import Preprocessor, assign_nearest, centroids
from src.pipeline import load_model, select
from src.profiling import ORDER, name_clusters
from src.validation import join_count


def test_preprocessor_clips_outliers(features):
    e = features[features["eligible"]]
    pre = Preprocessor().fit(e)
    extreme = e.iloc[[0]].copy()
    extreme["avg_distance_mi"] = 1e6
    x = pre.transform(extreme)
    assert np.isfinite(x).all() and np.abs(x).max() < 10


def test_assign_nearest_recovers_centroids():
    X = np.array([[0, 0], [0.1, 0], [10, 10], [10.1, 10]])
    lab = np.array([0, 0, 1, 1])
    assert (assign_nearest(X, centroids(X, lab)) == lab).all()


def test_join_count_detects_structure():
    labels = pd.Series([0, 0, 0, 1, 1, 1], index=range(6))
    adj = pd.DataFrame({"zone_a": [0, 1, 3, 4, 2], "zone_b": [1, 2, 4, 5, 3]})
    r = join_count(labels, adj, n_perm=199)
    assert r["same_cluster_neighbours_pct"] == 80 and r["lift"] > 1


def test_names_are_unique():
    prof = pd.DataFrame(np.random.default_rng(0).normal(size=(5, 15)),
                        columns=__import__("src.features", fromlist=["FEATURES"]).FEATURES)
    names = name_clusters(prof)
    assert len(set(names.values())) == 5


def test_selection_rule_respects_stability():
    t = pd.DataFrame({"model": ["K-Means"] * 3, "k": [4, 5, 6], "silhouette": [0.3, 0.28, 0.27],
                      "stability_ari": [0.9, 0.8, 0.8], "stability_ari_p10": [0.8, 0.71, 0.69],
                      "smallest_cluster": [30, 20, 12], "noise_pct": [0, 0, 0]})
    assert select(t)["k"] == 5


def test_saved_model_reproduces_published_archetypes(features):
    model = load_model()
    e = features[features["eligible"]]
    published = pd.read_csv("outputs/tables/zone_archetypes.csv", index_col=0)["archetype"].dropna()
    pred = model.predict_named(e)
    assert (pred.reindex(published.index) == published).all()
    assert set(pred) == set(ORDER)
