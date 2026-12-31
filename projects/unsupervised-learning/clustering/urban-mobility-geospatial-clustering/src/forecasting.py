"""Day-ahead ride-hail demand forecast per taxi zone and hour.

Setting: at the end of day D-1, forecast the requests of every zone for each hour of day D (what a dispatch or
driver-incentive team plans with). Only information available at that moment is used, so every lag is at least
24 hours old for the first hour of day D.

Backtest: train on January-August, early-stop on September-October, report on November-December (Thanksgiving and
Christmas included). Baselines: the same hour one week earlier (seasonal naive) and the mean of the same hour and
weekday over the previous four weeks.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config

HOLIDAYS_2024 = pd.to_datetime([
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02",
    "2024-10-14", "2024-11-11", "2024-11-28", "2024-11-29", "2024-12-24", "2024-12-25", "2024-12-31",
])
TRAIN_END = pd.Timestamp("2024-09-01")
VALID_END = pd.Timestamp("2024-11-01")
FEATURES = ["hour", "dow", "holiday", "day_before_holiday", "zone_cat", "archetype_cat",
            "lag_24", "lag_48", "lag_168", "lag_336", "same_hour_4w", "yesterday_total", "last_week_total",
            "zone_hour_level"]
PARAMS = dict(objective="poisson", learning_rate=0.05, num_leaves=127, min_data_in_leaf=50,
              feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
              seed=config.RANDOM_STATE, num_threads=0)


def hourly_panel(rh: pd.DataFrame, min_daily_requests: float = 5.0) -> pd.DataFrame:
    """Complete zone x hour grid of requests (zeros filled) for zones with at least ``min_daily_requests``."""
    daily = rh.groupby("zone")["pickups"].sum() / rh["date"].nunique()
    zones = daily.index[daily >= min_daily_requests]
    stamps = pd.date_range(rh["date"].min(), rh["date"].max() + pd.Timedelta(hours=23), freq="h")
    grid = pd.MultiIndex.from_product([zones, stamps], names=["zone", "ts"])
    s = (rh.assign(ts=rh["date"] + pd.to_timedelta(rh["hour"].astype(int), unit="h"))
         .set_index(["zone", "ts"])["pickups"])
    return s.reindex(grid, fill_value=0).rename("y").reset_index()


def add_features(panel: pd.DataFrame, archetype: pd.Series) -> pd.DataFrame:
    p = panel.sort_values(["zone", "ts"]).copy()
    g = p.groupby("zone")["y"]
    p["hour"] = p["ts"].dt.hour
    p["dow"] = p["ts"].dt.dayofweek
    day = p["ts"].dt.normalize()
    p["holiday"] = day.isin(HOLIDAYS_2024).astype(int)
    p["day_before_holiday"] = (day + pd.Timedelta(days=1)).isin(HOLIDAYS_2024).astype(int)
    for lag in (24, 48, 168, 336):
        p[f"lag_{lag}"] = g.shift(lag)
    p["same_hour_4w"] = sum(g.shift(168 * k) for k in range(1, 5)) / 4
    daily = p.groupby(["zone", day])["y"].transform("sum")
    p["yesterday_total"] = daily.groupby(p["zone"]).shift(24)
    p["last_week_total"] = daily.groupby(p["zone"]).shift(168)
    level = p[p["ts"] < TRAIN_END].groupby(["zone", "hour"])["y"].mean().rename("zone_hour_level")
    p = p.join(level, on=["zone", "hour"])
    p["archetype"] = p["zone"].map(archetype).fillna("Not clustered")
    p["zone_cat"] = p["zone"].astype("category")
    p["archetype_cat"] = p["archetype"].astype("category")
    return p.dropna(subset=["same_hour_4w"]).reset_index(drop=True)


def fit(p: pd.DataFrame) -> lgb.Booster:
    tr, va = p[p["ts"] < TRAIN_END], p[(p["ts"] >= TRAIN_END) & (p["ts"] < VALID_END)]
    dtr = lgb.Dataset(tr[FEATURES], tr["y"], categorical_feature=["zone_cat", "archetype_cat"])
    dva = lgb.Dataset(va[FEATURES], va["y"], reference=dtr)
    return lgb.train(PARAMS, dtr, num_boost_round=3000, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def backtest(p: pd.DataFrame, model: lgb.Booster) -> pd.DataFrame:
    """Test-period predictions of the model and both baselines."""
    te = p[p["ts"] >= VALID_END].copy()
    te["lightgbm"] = model.predict(te[FEATURES], num_iteration=model.best_iteration)
    te["seasonal_naive"] = te["lag_168"]
    te["four_week_mean"] = te["same_hour_4w"]
    return te


def wape(y: pd.Series, f: pd.Series) -> float:
    return float(np.abs(y - f).sum() / y.sum())


def scores(te: pd.DataFrame, models=("seasonal_naive", "four_week_mean", "lightgbm")) -> pd.DataFrame:
    """WAPE (%) at the zone-hour level, overall and per archetype."""
    rows = [{"segment": "All zones", **{m: 100 * wape(te["y"], te[m]) for m in models}}]
    for a, d in te.groupby("archetype"):
        rows.append({"segment": a, **{m: 100 * wape(d["y"], d[m]) for m in models}})
    return pd.DataFrame(rows).set_index("segment").round(1)
