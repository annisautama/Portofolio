"""Zone-level mobility features built from the aggregate tables.

One row per taxi zone. Every feature describes *behaviour* (how much, when, how far, to where). Coordinates and
borough are deliberately NOT features: if clusters still come out geographically coherent, that is evidence the
behavioural segments are real rather than an artefact of feeding the model a map.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.data_loader import load_lookup

FEATURE_GROUPS = {
    "Intensity": ["log_daily_trips", "net_inflow"],
    "Trip profile": ["avg_distance_mi", "avg_speed_mph", "tip_pct"],
    "Time of day / week": ["am_peak_pickup_share", "am_peak_dropoff_share", "pm_peak_pickup_share",
                           "pm_peak_dropoff_share", "night_share", "weekend_ratio"],
    "Connectivity": ["airport_share", "manhattan_share", "intra_borough_share", "destination_diversity"],
}
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]

FEATURE_LABELS = {
    "log_daily_trips": "Trips per day (log)",
    "net_inflow": "Net inflow (drop-offs vs pick-ups)",
    "avg_distance_mi": "Average trip distance (mi)",
    "avg_speed_mph": "Average speed (mph)",
    "tip_pct": "Tip % (card trips)",
    "am_peak_pickup_share": "Weekday 7-10h pick-up share",
    "am_peak_dropoff_share": "Weekday 7-10h drop-off share",
    "pm_peak_pickup_share": "Weekday 16-19h pick-up share",
    "pm_peak_dropoff_share": "Weekday 16-19h drop-off share",
    "night_share": "Night (22-5h) share",
    "weekend_ratio": "Weekend vs weekday activity",
    "airport_share": "Trips to / from airports",
    "manhattan_share": "Trips to / from Manhattan",
    "intra_borough_share": "Trips within own borough",
    "destination_diversity": "Destination diversity (entropy)",
}


def day_counts(months: list[str]) -> tuple[int, int]:
    """Number of weekdays and weekend days covered by ``months``."""
    days = pd.DatetimeIndex([])
    for m in months:
        start = pd.Timestamp(m + "-01")
        days = days.append(pd.date_range(start, start + pd.offsets.MonthEnd(0)))
    weekend = int((days.day_of_week >= 5).sum())
    return len(days) - weekend, weekend


def _entropy(p: pd.Series) -> float:
    p = p[p > 0] / p.sum()
    return float(-(p * np.log(p)).sum())


def build_zone_features(zone_hour: pd.DataFrame, od_month: pd.DataFrame, months: list[str] | None = None,
                        min_daily_activity: float = config.MIN_DAILY_ACTIVITY) -> pd.DataFrame:
    """Return one row per zone with :data:`FEATURES` plus context columns (borough, name, activity, eligible)."""
    months = months or config.ANALYSIS_MONTHS
    zh = zone_hour[zone_hour["month"].isin(months)]
    od = od_month[od_month["month"].isin(months)]
    n_weekday, n_weekend = day_counts(months)
    n_days = n_weekday + n_weekend
    lookup = load_lookup().set_index("LocationID")

    # ---- volume and timing (zone_hour)
    piv = zh.groupby(["zone", "role", "weekend", "hour"])["trips"].sum()
    by_role = piv.groupby(["zone", "role"]).sum().unstack(fill_value=0)
    pickups, dropoffs = by_role.get("pickup", 0), by_role.get("dropoff", 0)
    activity = (pickups + dropoffs).rename("activity")

    wk = piv.xs(False, level="weekend")
    def weekday_share(role, hours):
        r = wk.xs(role, level="role")
        num = r[r.index.get_level_values("hour").isin(list(hours))].groupby("zone").sum()
        return (num / r.groupby("zone").sum()).reindex(activity.index).fillna(0)

    all_hours = piv.groupby(["zone", "hour"]).sum()
    night = all_hours[all_hours.index.get_level_values("hour").isin(config.NIGHT)].groupby("zone").sum()
    weekend_daily = piv.xs(True, level="weekend").groupby("zone").sum() / n_weekend
    weekday_daily = wk.groupby("zone").sum() / n_weekday

    f = pd.DataFrame(index=activity.index)
    f["daily_trips"] = activity / n_days
    f["log_daily_trips"] = np.log10(f["daily_trips"])
    f["net_inflow"] = (dropoffs - pickups) / activity
    f["am_peak_pickup_share"] = weekday_share("pickup", config.AM_PEAK)
    f["am_peak_dropoff_share"] = weekday_share("dropoff", config.AM_PEAK)
    f["pm_peak_pickup_share"] = weekday_share("pickup", config.PM_PEAK)
    f["pm_peak_dropoff_share"] = weekday_share("dropoff", config.PM_PEAK)
    f["night_share"] = (night / activity).reindex(f.index).fillna(0)
    f["weekend_ratio"] = (weekend_daily / weekday_daily).reindex(f.index)

    # ---- trip profile and connectivity (od_month): every trip that starts OR ends in the zone
    pair = od.groupby(["PULocationID", "DOLocationID"])[["trips", "distance", "duration_min", "card_tip", "card_fare"]].sum().reset_index()
    out_ = pair.rename(columns={"PULocationID": "zone", "DOLocationID": "other"})
    in_ = pair.rename(columns={"DOLocationID": "zone", "PULocationID": "other"})
    in_ = in_[in_["zone"] != in_["other"]]                      # intra-zone trips counted once
    both = pd.concat([out_, in_], ignore_index=True)
    both["zone_borough"] = both["zone"].map(lookup["Borough"])
    both["other_borough"] = both["other"].map(lookup["Borough"])

    g = both.groupby("zone")
    tot = g["trips"].sum()
    f["avg_distance_mi"] = g["distance"].sum() / tot
    f["avg_speed_mph"] = g["distance"].sum() / (g["duration_min"].sum() / 60)
    f["tip_pct"] = 100 * g["card_tip"].sum() / g["card_fare"].sum()
    w = both.assign(airport=both["other"].isin(list(config.AIRPORT_ZONES)) * both["trips"],
                    manhattan=(both["other_borough"] == "Manhattan") * both["trips"],
                    intra=(both["other_borough"] == both["zone_borough"]) * both["trips"]).groupby("zone")
    f["airport_share"] = w["airport"].sum() / tot
    f["manhattan_share"] = w["manhattan"].sum() / tot
    f["intra_borough_share"] = w["intra"].sum() / tot
    n_zones = both["other"].nunique()
    f["destination_diversity"] = g.apply(lambda d: _entropy(d.groupby("other")["trips"].sum()), include_groups=False) / np.log(n_zones)

    f = f.reindex(columns=["daily_trips"] + FEATURES)
    f.index = f.index.astype(int)
    f.index.name = "zone"
    f.insert(0, "borough", lookup["Borough"].reindex(f.index).values)
    f.insert(1, "zone_name", lookup["Zone"].reindex(f.index).values)
    f["eligible"] = (f["daily_trips"] >= min_daily_activity) & f[FEATURES].notna().all(axis=1)
    return f


def monthly_features(zone_hour: pd.DataFrame, od_month: pd.DataFrame, months: list[str]) -> dict[str, pd.DataFrame]:
    return {m: build_zone_features(zone_hour, od_month, [m]) for m in months}
