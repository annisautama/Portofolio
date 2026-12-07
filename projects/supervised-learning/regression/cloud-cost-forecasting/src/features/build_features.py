"""Forecasting features.

A forecast is made at the END of an origin day t, for the cost summed over the next h days (t+1 .. t+h).
Every feature must be known at the end of day t:

  * cost history up to t            (lags, rolling statistics, momentum)
  * usage history up to t           (same-day usage of the target days is NOT known in advance)
  * calendar of the target window   (weekends, month end, Black Friday, holiday freeze)
  * known-in-advance price changes  (savings plan, storage tiering, GPU migration: contracts are signed before)

Run:  python -m src.features.build_features
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.data.validate import load_clean

CALENDAR_FLAGS = ["is_weekend", "is_month_end", "is_black_friday", "is_holiday_freeze", "is_quarter_end"]


def calendar_flags(dates: pd.DatetimeIndex) -> pd.DataFrame:
    from src.data.generate_data import _calendar  # single definition of the business calendar
    cal = _calendar(pd.DatetimeIndex(dates))
    return cal[CALENDAR_FLAGS].astype(int).set_index(pd.DatetimeIndex(dates))


def price_schedule(dates: pd.DatetimeIndex, workload: str) -> pd.DataFrame:
    """Contracted unit prices per day: known in advance, so usable for future days."""
    dates = pd.DatetimeIndex(dates)
    p = config.WORKLOADS[workload]
    compute = np.full(len(dates), p["price"])
    if workload == "ml-training":
        mig = dates >= config.GPU_MIGRATION_START
        # Same work runs on GPU_MIGRATION_SCALE x more, cheaper instances.
        compute = np.where(mig, config.GPU_MIGRATION_PRICE * config.GPU_MIGRATION_SCALE, compute)
    if workload in config.SAVINGS_PLAN_WORKLOADS:
        compute = compute * np.where(dates >= config.SAVINGS_PLAN_START, 1 - config.SAVINGS_PLAN_DISCOUNT, 1.0)
    storage = np.where((workload == "storage-archive") & (dates >= config.STORAGE_TIERING_START),
                       config.STORAGE_TIERING_PRICE, config.STORAGE_PRICE_GB_MONTH)
    return pd.DataFrame({"compute_price_idx": compute, "storage_price_idx": storage}, index=dates)


def _series_features(g: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    w = g[config.SERIES].iloc[0]
    g = g.set_index(config.DATE).sort_index()
    y = g[config.TARGET]
    f = pd.DataFrame(index=g.index)
    f[config.SERIES] = w
    f["workload_type"] = g["workload_type"]
    # ---- cost history (named relative to the first target day t+1, as in the original design)
    f["lag_1"] = y
    f["lag_7"] = y.shift(6)
    f["lag_14"] = y.shift(13)
    f["rolling_mean_7"] = y.rolling(7).mean()
    f["rolling_std_7"] = y.rolling(7).std()
    f["rolling_mean_28"] = y.rolling(28).mean()
    f["rolling_min_7"] = y.rolling(7).min()
    f["rolling_max_7"] = y.rolling(7).max()
    # scale-free versions: trees cannot extrapolate levels they have never seen, but they can learn ratios
    base = f["rolling_mean_7"]
    for c in ["lag_1", "lag_7", "lag_14", "rolling_mean_28", "rolling_min_7", "rolling_max_7"]:
        f[f"{c}_rel"] = f[c] / base
    f["cv_7"] = f["rolling_std_7"] / base
    f["trend_28_vs_7"] = f["rolling_mean_7"] / f["rolling_mean_28"]
    for c in config.COST_COMPONENTS:
        f[f"share_{c}"] = (g[c].rolling(7).sum() / y.rolling(7).sum())
    # ---- usage history (up to t only)
    f["cpu_utilization"] = g["cpu_utilization"]
    f["memory_utilization"] = g["memory_utilization"]
    f["cpu_mean_7"] = g["cpu_utilization"].rolling(7).mean()
    f["instance_count"] = g["instance_count"]
    f["instance_change_7"] = g["instance_count"] / g["instance_count"].rolling(7).mean()
    f["network_change_7"] = g["network_gb"] / g["network_gb"].rolling(7).mean()
    f["storage_growth_7"] = g["storage_gb"] / g["storage_gb"].shift(7)
    f["deployment_count_7"] = g["deployment_count"].rolling(7).sum()
    # ---- calendar of the origin day
    f["day_of_week"] = g.index.day_of_week

    full_dates = pd.date_range(g.index.min(), g.index.max() + pd.Timedelta(days=max(horizons)))
    cal = calendar_flags(full_dates)
    prices = price_schedule(full_dates, w)
    out = {}
    for h in horizons:
        fh = f.copy()
        # calendar composition of the target window t+1 .. t+h
        win = cal.rolling(h).sum().shift(-h).reindex(f.index)
        for c in CALENDAR_FLAGS:
            fh[f"win_{c}"] = win[c] / h
        fh["target_day_of_week"] = (f.index + pd.Timedelta(days=1)).day_of_week if h == 1 else -1
        # known price change between the origin day and the target window
        pw = prices.rolling(h).mean().shift(-h).reindex(f.index)
        p0 = prices.reindex(f.index)
        fh["planned_price_factor"] = (
            fh["share_compute_cost"] * pw["compute_price_idx"] / p0["compute_price_idx"]
            + fh["share_storage_cost"] * pw["storage_price_idx"] / p0["storage_price_idx"]
            + fh["share_network_cost"] + fh["share_other_cost"])
        # ---- target: cost summed over t+1 .. t+h, and its scale-free ratio to the recent level
        fh["target"] = y.rolling(h).sum().shift(-h)
        fh["target_ratio"] = fh["target"] / (h * base)
        fh["horizon"] = h
        out[h] = fh
    return out


def build_features(df: pd.DataFrame, horizons: list[int] = config.HORIZONS) -> dict[int, pd.DataFrame]:
    """Return {horizon: feature table indexed by (workload, origin date)}."""
    parts = {h: [] for h in horizons}
    for _, g in df.groupby(config.SERIES):
        for h, fh in _series_features(g, horizons).items():
            parts[h].append(fh)
    result = {}
    for h in horizons:
        t = pd.concat(parts[h]).rename_axis(config.DATE).reset_index()
        t = t.dropna(subset=["lag_14", "rolling_mean_28", "storage_growth_7"])
        result[h] = t.sort_values([config.DATE, config.SERIES]).reset_index(drop=True)
    return result


FEATURES = [
    "lag_1_rel", "lag_7_rel", "lag_14_rel", "rolling_mean_28_rel", "rolling_min_7_rel", "rolling_max_7_rel",
    "cv_7", "trend_28_vs_7",
    "share_compute_cost", "share_storage_cost", "share_network_cost",
    "cpu_utilization", "memory_utilization", "cpu_mean_7", "instance_change_7", "network_change_7",
    "storage_growth_7", "deployment_count_7", "day_of_week", "target_day_of_week",
    "win_is_weekend", "win_is_month_end", "win_is_black_friday", "win_is_holiday_freeze", "win_is_quarter_end",
    "planned_price_factor",
]
CATEGORICAL = [config.SERIES]
# Level features (in dollars), used only in the "raw target" comparison that shows why levels fail.
LEVEL_FEATURES = ["lag_1", "lag_7", "lag_14", "rolling_mean_7", "rolling_std_7", "rolling_mean_28", "instance_count"]


def main() -> None:
    tables = build_features(load_clean())
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for h, t in tables.items():
        t.to_parquet(config.PROCESSED_DIR / f"features_h{h}.parquet", index=False)
        print(f"h={h:>2}: {len(t):,} rows, {len(FEATURES)} features")


if __name__ == "__main__":
    main()
