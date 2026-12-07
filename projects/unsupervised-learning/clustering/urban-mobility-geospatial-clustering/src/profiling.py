"""Turn cluster ids into named, explainable mobility archetypes."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

from src import config
from src.features import FEATURE_LABELS, FEATURES

# Archetype names are assigned AFTER clustering, from the centroid profile (z-scores). Each rule picks the
# not-yet-named cluster with the highest score; the order goes from the most distinctive signature to the least.
NAME_RULES = [
    ("Airport Catchment", lambda z: z["airport_share"] - z["destination_diversity"]),
    ("Manhattan Core", lambda z: z["log_daily_trips"] + z["manhattan_share"] - z["avg_distance_mi"]),
    ("Gateways & Pick-up Hubs", lambda z: z["pm_peak_pickup_share"] - z["net_inflow"] - z["am_peak_pickup_share"]),
    ("Outer-Borough Residential", lambda z: z["am_peak_pickup_share"] - z["tip_pct"] - z["log_daily_trips"]),
    ("Inner-Ring Neighbourhoods", lambda z: z["night_share"] + z["weekend_ratio"] + z["net_inflow"]),
]

DESCRIPTIONS = {
    "Manhattan Core": "Midtown, the Upper East and West Side, Chelsea and the Villages: the densest taxi market, short slow trips "
                      "that stay inside Manhattan, high tips.",
    "Gateways & Pick-up Hubs": "JFK, LaGuardia, the Financial District, Downtown Brooklyn and transit hubs such as Jamaica: "
                               "places where trips start, peaking in the evening rush.",
    "Inner-Ring Neighbourhoods": "Lower East Side, Williamsburg, Astoria, Park Slope, LIC: residential areas that receive "
                                 "evening, night and weekend trips.",
    "Outer-Borough Residential": "The Bronx and central / south Brooklyn: low taxi volume, morning departures, long trips, "
                                 "mostly cash (low recorded tips).",
    "Airport Catchment": "South-east Queens around JFK: few taxi trips, almost half of them to or from an airport.",
}

COLORS = {
    "Manhattan Core": "#1f4e79",
    "Gateways & Pick-up Hubs": "#e67e22",
    "Inner-Ring Neighbourhoods": "#8e44ad",
    "Outer-Borough Residential": "#27ae60",
    "Airport Catchment": "#c0392b",
}
ORDER = list(COLORS)
NOT_CLUSTERED = "Not clustered (< 5 trips/day)"
NOT_CLUSTERED_COLOR = "#d5d8dc"


def centroid_profile(X: np.ndarray, labels: np.ndarray, features: list[str] = FEATURES) -> pd.DataFrame:
    """Mean standardised value of each feature per cluster (rows = clusters)."""
    return pd.DataFrame(X, columns=features).groupby(labels).mean()


def name_clusters(profile: pd.DataFrame) -> dict[int, str]:
    remaining = list(profile.index)
    names = {}
    for name, rule in NAME_RULES:
        if not remaining:
            break
        scores = {c: rule(profile.loc[c]) for c in remaining}
        best = max(scores, key=scores.get)
        names[best] = name
        remaining.remove(best)
    for i, c in enumerate(remaining):
        names[c] = f"Segment {i + 1}"
    return names


def describe(features: pd.DataFrame, archetype: pd.Series) -> pd.DataFrame:
    """Human-readable profile in original units: one row per archetype."""
    d = features.assign(archetype=archetype)
    g = d.groupby("archetype")
    out = pd.DataFrame({
        "zones": g.size(),
        "share_of_trips_pct": 100 * g["daily_trips"].sum() / d["daily_trips"].sum(),
        "median_trips_per_day": g["daily_trips"].median(),
    })
    med = g[[c for c in FEATURES if c != "log_daily_trips"]].median()
    out = out.join(med)
    out["main_boroughs"] = g["borough"].agg(lambda s: ", ".join(f"{b} {n}" for b, n in s.value_counts().head(3).items()))
    out["example_zones"] = g.apply(lambda x: ", ".join(x.sort_values("daily_trips", ascending=False)["zone_name"].head(4)),
                                   include_groups=False)
    return out.sort_values("share_of_trips_pct", ascending=False)


def distinctive_features(profile: pd.DataFrame, names: dict[int, str], top: int = 3) -> dict[str, list[str]]:
    out = {}
    for c, row in profile.iterrows():
        s = row.reindex(row.abs().sort_values(ascending=False).index)[:top]
        out[names[c]] = [f"{FEATURE_LABELS[f]} {'high' if v > 0 else 'low'} ({v:+.1f} sd)" for f, v in s.items()]
    return out


def surrogate_tree(features: pd.DataFrame, archetype: pd.Series, max_depth: int = 3) -> tuple[DecisionTreeClassifier, float, str]:
    """A shallow decision tree that re-creates the archetypes from raw features: a readable rule set.

    Fidelity (accuracy of the tree against the cluster labels, 5-fold cross-validated) tells how much of the
    segmentation those few rules explain.
    """
    from sklearn.model_selection import cross_val_score

    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=5, random_state=config.RANDOM_STATE)
    fidelity = cross_val_score(tree, features[FEATURES], archetype, cv=5).mean()
    tree.fit(features[FEATURES], archetype)
    rules = export_text(tree, feature_names=[FEATURE_LABELS[f] for f in FEATURES], decimals=2)
    return tree, float(fidelity), rules
