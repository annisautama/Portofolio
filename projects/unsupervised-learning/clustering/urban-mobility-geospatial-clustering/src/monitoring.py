"""Score new months with the fitted archetype model and flag zones that drift."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.clustering import ArchetypeModel
from src.features import build_zone_features


def score_month(model: ArchetypeModel, zone_hour: pd.DataFrame, od_month: pd.DataFrame, month: str,
                reference: pd.Series | None = None, distance_threshold: float | None = None) -> pd.DataFrame:
    """Assign each eligible zone of ``month`` to an archetype.

    * ``changed``  : archetype differs from the reference (annual) archetype
    * ``atypical`` : the zone is further from its nearest centroid than ``distance_threshold`` (it fits no archetype well)
    """
    f = build_zone_features(zone_hour, od_month, [month])
    f = f[f["eligible"]]
    out = f[["borough", "zone_name", "daily_trips"]].copy()
    out["archetype"] = model.predict_named(f)
    out["distance"] = model.distance_to_center(f)
    out["month"] = month
    if reference is not None:
        out["reference"] = reference.reindex(out.index)
        out["changed"] = out["reference"].notna() & (out["archetype"] != out["reference"])
    if distance_threshold is not None:
        out["atypical"] = out["distance"] > distance_threshold
    return out


def training_distance_threshold(model: ArchetypeModel, features: pd.DataFrame, q: float = 0.95) -> float:
    return float(np.quantile(model.distance_to_center(features[features["eligible"]]), q))


def score_months(model: ArchetypeModel, zone_hour: pd.DataFrame, od_month: pd.DataFrame, months: list[str],
                 reference: pd.Series, distance_threshold: float) -> pd.DataFrame:
    return pd.concat([score_month(model, zone_hour, od_month, m, reference, distance_threshold) for m in months])
