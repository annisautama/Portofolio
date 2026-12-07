"""Causal behavioural features: every value uses only the current and past seconds of the same trip."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["trip_id", "second"]).copy()
    g = out.groupby("trip_id", sort=False)

    out["speed_ratio"] = out["speed"] / out["design_speed"].replace(0, np.nan)
    out["over_limit_kmh"] = (out["speed"] - out["design_speed"]).clip(lower=0)
    out["is_night"] = ((out["observation_hour"] >= 18) | (out["observation_hour"] < 6)).astype(int)

    def roll(col, w, fn):
        return g[col].transform(lambda s: getattr(s.rolling(w, min_periods=1), fn)())

    out["speed_mean_30s"] = roll("speed", 30, "mean")
    out["speed_std_30s"] = roll("speed", 30, "std").fillna(0)
    out["speed_max_30s"] = roll("speed", 30, "max")
    out["accel_std_30s"] = roll("acceleration", 30, "std").fillna(0)
    out["_harsh_a"] = (out["acceleration"] > config.HARSH_ACCEL_MS2).astype(int)
    out["_harsh_b"] = (out["acceleration"] < config.HARSH_BRAKE_MS2).astype(int)
    out["_speeding"] = (out["speed"] > out["design_speed"]).astype(int)
    g = out.groupby("trip_id", sort=False)
    out["harsh_accel_30s"] = g["_harsh_a"].transform(lambda s: s.rolling(30, min_periods=1).sum())
    out["harsh_brake_30s"] = g["_harsh_b"].transform(lambda s: s.rolling(30, min_periods=1).sum())
    out["speeding_share_60s"] = g["_speeding"].transform(lambda s: s.rolling(60, min_periods=1).mean())
    out["throttle_mean_30s"] = roll("throttle_position", 30, "mean")
    out["rpm_std_30s"] = roll("rpm", 30, "std").fillna(0)
    # Heart rate relative to the driver's own running baseline in this trip (expanding = past only).
    out["hr_delta"] = out["heart_rate"] - g["heart_rate"].transform(lambda s: s.expanding().mean())
    return out.drop(columns=["_harsh_a", "_harsh_b", "_speeding"]).sort_index()
