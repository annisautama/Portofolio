"""High-volume for-hire (Uber / Lyft) trips: download, clean and aggregate to zone x date x hour.

The full aggregate is keyed by taxi zone, local date and hour:

* demand side (by pick-up zone, hour of the *request*): requests that became trips, rider wait from request to
  pick-up, driver arrival time (Uber only: Lyft does not report ``on_scene_datetime``), fare and driver pay
* supply side (by drop-off zone, hour of drop-off): every drop-off frees a driver in that zone

Two compact tables are committed (the full aggregate, ~70 MB, stays a local cache):

* ``rh_hourly.parquet``  : zone x date x hour counts (requests, drop-offs, Uber arrival times) for forecasting
* ``rh_profile.parquet`` : zone x month x weekday/weekend x hour sums of every measure, with the number of
  calendar days, for the marketplace analysis

Each raw monthly file (~480 MB) is deleted after aggregation. Nothing below a zone-date-hour count is stored.

Usage:  python -m src.ridehail
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.data_loader import _download, trip_file

COLUMNS = ["hvfhs_license_num", "request_datetime", "on_scene_datetime", "pickup_datetime", "dropoff_datetime",
           "PULocationID", "DOLocationID", "trip_miles", "trip_time", "base_passenger_fare", "driver_pay"]
MAX_WAIT_MIN = 60.0            # a request-to-pick-up wait above an hour is a scheduled ride, not on-demand
LONG_WAIT_MIN = 10.0           # rider waits more than 10 minutes from request to pick-up
LONG_ETA_MIN = 8.0             # driver needs more than 8 minutes to arrive (about the Uber 95th percentile)
UBER = "HV0003"


def clean(t: pd.DataFrame, month: str) -> pd.DataFrame:
    """The project's data-quality rules, adapted to for-hire trips."""
    start = pd.Timestamp(f"{month}-01")
    end = start + pd.offsets.MonthBegin(1)
    minutes = t["trip_time"] / 60
    keep = (
        t["request_datetime"].between(start, end, inclusive="left")
        & minutes.between(config.MIN_DURATION_MIN, config.MAX_DURATION_MIN)
        & t["trip_miles"].between(config.MIN_DISTANCE_MI, config.MAX_DISTANCE_MI)
        & (t["trip_miles"] / (minutes / 60) <= config.MAX_SPEED_MPH)
        & t["base_passenger_fare"].between(config.MIN_FARE, config.MAX_FARE)
        & ~t["PULocationID"].isin(config.UNKNOWN_ZONES)
        & ~t["DOLocationID"].isin(config.UNKNOWN_ZONES)
    )
    return t[keep]


def aggregate_month(t: pd.DataFrame) -> pd.DataFrame:
    wait = (t["pickup_datetime"] - t["request_datetime"]).dt.total_seconds() / 60
    eta = (t["on_scene_datetime"] - t["request_datetime"]).dt.total_seconds() / 60
    ok_wait = wait.between(0, MAX_WAIT_MIN)
    ok_eta = (t["hvfhs_license_num"] == UBER) & eta.between(0, MAX_WAIT_MIN)
    d = pd.DataFrame({
        "zone": t["PULocationID"].astype("int16"),
        "date": t["request_datetime"].dt.normalize(),
        "hour": t["request_datetime"].dt.hour.astype("int8"),
        "pickups": 1,
        "uber_pickups": (t["hvfhs_license_num"] == UBER).astype("int32"),
        "wait_n": ok_wait.astype("int32"),
        "wait_sum": wait.where(ok_wait, 0.0),
        "long_wait": (ok_wait & (wait > LONG_WAIT_MIN)).astype("int32"),
        "eta_n": ok_eta.astype("int32"),
        "eta_sum": eta.where(ok_eta, 0.0),
        "long_eta": (ok_eta & (eta > LONG_ETA_MIN)).astype("int32"),
        "fare_sum": t["base_passenger_fare"],
        "driver_pay_sum": t["driver_pay"],
        "trip_hours_sum": t["trip_time"] / 3600,
        "miles_sum": t["trip_miles"],
    })
    demand = d.groupby(["zone", "date", "hour"], observed=True).sum()
    supply = (t.assign(zone=t["DOLocationID"].astype("int16"), date=t["dropoff_datetime"].dt.normalize(),
                       hour=t["dropoff_datetime"].dt.hour.astype("int8"))
              .groupby(["zone", "date", "hour"]).size().rename("dropoffs"))
    out = demand.join(supply, how="outer").fillna(0).reset_index()
    ints = ["pickups", "uber_pickups", "wait_n", "long_wait", "eta_n", "long_eta", "dropoffs"]
    out[ints] = out[ints].astype("int32")
    floats = ["wait_sum", "eta_sum", "fare_sum", "driver_pay_sum", "trip_hours_sum", "miles_sum"]
    out[floats] = out[floats].astype("float32")
    return out


def build(months=config.RIDEHAIL_MONTHS, keep_raw_month=config.FHVHV_MONTH) -> pd.DataFrame:
    parts, quality = [], []
    cache = config.PROCESSED_DIR / "rh_parts"
    cache.mkdir(parents=True, exist_ok=True)
    for month in months:
        part = cache / f"{month}.parquet"
        if not part.exists():
            path = _download(f"{config.TLC_BASE_URL}/trip-data/fhvhv_tripdata_{month}.parquet",
                             trip_file("fhvhv", month))
            raw = pd.read_parquet(path, columns=COLUMNS)
            kept = clean(raw, month)
            aggregate_month(kept).to_parquet(part, index=False)
            pd.DataFrame([{"month": month, "rows": len(raw), "kept": len(kept)}]).to_parquet(
                cache / f"{month}_quality.parquet", index=False)
            del raw, kept
            if month != keep_raw_month:
                path.unlink()
            print(month, "done", flush=True)
        parts.append(pd.read_parquet(part))
        quality.append(pd.read_parquet(cache / f"{month}_quality.parquet"))
    # a trip requested late on the last day of a month can drop off in the next month's file: re-sum
    out = (pd.concat(parts).groupby(["zone", "date", "hour"], as_index=False).sum()
           .sort_values(["zone", "date", "hour"]).reset_index(drop=True))
    out = out[out["date"].dt.year == int(months[0][:4])]
    out.to_parquet(cache / "rh_zone_hour.parquet", index=False)
    write_compact(out)
    pd.concat(quality).to_parquet(config.PROCESSED_DIR / "rh_quality.parquet", index=False)
    return out


def write_compact(full: pd.DataFrame) -> None:
    opts = dict(index=False, compression="zstd", compression_level=19)
    hourly = full[["zone", "date", "hour", "pickups", "dropoffs", "eta_n", "long_eta"]].copy()
    hourly["date"] = hourly["date"].astype("datetime64[s]")
    hourly.to_parquet(config.PROCESSED_DIR / "rh_hourly.parquet", **opts)
    profile(full).to_parquet(config.PROCESSED_DIR / "rh_profile.parquet", **opts)


def profile(full: pd.DataFrame) -> pd.DataFrame:
    keys = ["zone", "month", "weekend", "hour"]
    d = full.assign(month=full["date"].dt.month.astype("int8"),
                    weekend=(full["date"].dt.day_of_week >= 5).astype("int8"))
    out = d.drop(columns=["date"]).groupby(keys, as_index=False).sum()
    cal = pd.Series(pd.date_range(full["date"].min(), full["date"].max(), freq="D"))
    days = (pd.DataFrame({"month": cal.dt.month.astype("int8"), "weekend": (cal.dt.day_of_week >= 5).astype("int8")})
            .value_counts().rename("days").reset_index())
    return out.merge(days, on=["month", "weekend"], how="left")


def load_hourly() -> pd.DataFrame:
    return pd.read_parquet(config.PROCESSED_DIR / "rh_hourly.parquet")


def load_profile() -> pd.DataFrame:
    return pd.read_parquet(config.PROCESSED_DIR / "rh_profile.parquet")


def summary(df: pd.DataFrame) -> dict:
    return {"trips": int(df["pickups"].sum()),
            "mean_wait_min": float(df["wait_sum"].sum() / df["wait_n"].sum()),
            "long_wait_share": float(df["long_wait"].sum() / df["wait_n"].sum()),
            "driver_share_of_fare": float(df["driver_pay_sum"].sum() / df["fare_sum"].sum()),
            "zones": int(np.unique(df["zone"]).size)}


if __name__ == "__main__":
    print(summary(build()))
