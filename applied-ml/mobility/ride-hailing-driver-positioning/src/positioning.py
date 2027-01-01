"""Where should a driver wait? A one-hop repositioning rule built on the day-ahead forecast.

Decision: a driver has just dropped a passenger in zone X at hour h. Stay, or move to a neighbouring zone?

Score of a zone-hour = forecast requests / (expected drop-offs + 1): requests per driver that becomes free there.
Expected drop-offs are the mean of the same hour over the previous four weeks, so the score uses only information
available the day before. The rule picks the best of X and its neighbours.

The data has no count of idle drivers, so the rule is checked against two signs of a driver shortage that it never
saw: realised requests per drop-off, and the share of Uber requests where the driver needed more than 8 minutes to
arrive. It also ignores the market response: if every driver followed it, the shortage it points to would close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_GAIN = 0.25   # move only when a neighbour's score is at least 25 % higher (moving costs time and fuel)


def add_supply(te: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    """Join realised drop-offs and arrival times, and the 4-week same-hour drop-off mean, to the test forecasts."""
    h = hourly.assign(ts=hourly["date"].astype("datetime64[us]") + pd.to_timedelta(hourly["hour"].astype(int), unit="h"))
    stamps = pd.date_range(h["ts"].min(), h["ts"].max(), freq="h")
    zones = te["zone"].unique()
    grid = pd.MultiIndex.from_product([zones, stamps], names=["zone", "ts"])
    s = h.set_index(["zone", "ts"])[["dropoffs", "eta_n", "long_eta"]].reindex(grid, fill_value=0).reset_index()
    g = s.groupby("zone")["dropoffs"]
    s["dropoffs_4w"] = sum(g.shift(168 * k) for k in range(1, 5)) / 4
    out = te.merge(s, on=["zone", "ts"], how="left")
    out["score"] = out["lightgbm"] / (out["dropoffs_4w"] + 1)
    out["pressure"] = out["y"] / (out["dropoffs"] + 1)
    out["long_eta_pct"] = 100 * out["long_eta"] / out["eta_n"].where(out["eta_n"] > 0)
    return out


def recommend(df: pd.DataFrame, adjacency: pd.DataFrame, by: str = "score", min_gain: float = 0.0) -> pd.DataFrame:
    """For every (zone, hour) the zone among itself and its neighbours with the highest ``by``.

    With ``min_gain`` the driver moves only when the best neighbour beats the current zone by that fraction."""
    zones = set(df["zone"])
    pairs = pd.concat([adjacency.rename(columns={"zone_a": "zone", "zone_b": "cand"}),
                       adjacency.rename(columns={"zone_b": "zone", "zone_a": "cand"}),
                       pd.DataFrame({"zone": sorted(zones), "cand": sorted(zones)})])
    pairs = pairs[pairs["zone"].isin(zones) & pairs["cand"].isin(zones)]
    cand = pairs.merge(df[["zone", "ts", by]].rename(columns={"zone": "cand"}), on="cand")
    best = cand.loc[cand.groupby(["zone", "ts"])[by].idxmax(), ["zone", "ts", "cand", by]]
    own = df.set_index(["zone", "ts"])[by].rename("own")
    best = best.join(own, on=["zone", "ts"])
    stay = best[by] < (1 + min_gain) * best["own"]
    best.loc[stay, "cand"] = best.loc[stay, "zone"]
    return best[["zone", "ts", "cand"]].rename(columns={"cand": "target"})


def evaluate(df: pd.DataFrame, adjacency: pd.DataFrame) -> pd.DataFrame:
    """Realised shortage where the driver ends up, weighted by where drivers actually drop off.

    Policies: stay where the trip ended; move to the neighbour with the most forecast requests; move by the score;
    and an oracle that knows the realised requests per drop-off (an upper bound, not a policy)."""
    real = df.set_index(["zone", "ts"])[["pressure", "long_eta", "eta_n"]]
    base = df[df["dropoffs"] > 0][["zone", "ts", "dropoffs"]]
    policies = {"Stay": (None, 0), "Busiest neighbour": ("lightgbm", 0), "Score (forecast)": ("score", 0),
                f"Score, move only if +{MIN_GAIN:.0%}": ("score", MIN_GAIN), "Oracle": ("pressure", 0)}
    rows = []
    for name, (by, gain) in policies.items():
        tgt = base.assign(target=base["zone"]) if by is None else base.merge(recommend(df, adjacency, by, gain),
                                                                               on=["zone", "ts"])
        r = tgt.join(real, on=["target", "ts"])
        w = r["dropoffs"]
        rows.append({"policy": name,
                     "moves_pct": 100 * float(np.average(r["target"] != r["zone"], weights=w)),
                     "requests_per_dropoff": float(np.average(r["pressure"], weights=w)),
                     "long_eta_pct": float(100 * (r["long_eta"] * w).sum() / (r["eta_n"] * w).sum())})
    return pd.DataFrame(rows).set_index("policy").round(2)
