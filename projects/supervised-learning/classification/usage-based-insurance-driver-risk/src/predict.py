"""Inference: per-second risk probabilities and a trip-level UBI risk card."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src import config
from src.risk import ubi_tier

CLASS_KEYS = ["low", "medium", "high", "very_high"]


def load_artifact(path=config.FINAL_MODEL_PATH) -> dict:
    """Artifact = {'model': fitted pipeline, 'features': list, 'metadata': dict}."""
    return joblib.load(path)


def predict_proba(df: pd.DataFrame, artifact: dict) -> np.ndarray:
    model = artifact["model"]
    p = np.zeros((len(df), 4))
    p[:, model.classes_] = model.predict_proba(df[artifact["features"]])
    return p


def score_trip(trip: pd.DataFrame, artifact: dict, explain: bool = False, top_n: int = 4) -> dict:
    """Aggregate one trip (1 row per second) into a UBI risk card."""
    p = predict_proba(trip, artifact)
    score = float(100 * (p @ np.arange(4)).mean() / 3)
    card = {
        "trip_id": trip["trip_id"].iloc[0] if "trip_id" in trip else None,
        "driver": trip["driver"].iloc[0] if "driver" in trip else None,
        "minutes": len(trip) / 60,
        "risk_score": score,
        "tier": ubi_tier(score),
        **{f"share_{k}": float(p[:, i].mean()) for i, k in enumerate(CLASS_KEYS)},
    }
    if explain:
        from catboost import Pool

        pipe = artifact["model"]
        cb = pipe.named_steps["model"]
        Xt = pipe[:-1].transform(trip[artifact["features"]])
        sv = np.asarray(cb.get_feature_importance(Pool(Xt), type="ShapValues"))  # (n, classes, features+1)
        elevated = sv[:, 2, :-1] + sv[:, 3, :-1]
        contrib = pd.Series(elevated.mean(0), index=artifact["features"]).sort_values(ascending=False)
        card["top_drivers"] = [f"{f} (+{v:.2f})" for f, v in contrib.head(top_n).items() if v > 0]
    return card
