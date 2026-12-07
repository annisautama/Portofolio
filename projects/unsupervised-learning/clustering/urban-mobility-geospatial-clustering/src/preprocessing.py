"""Clean raw TLC trip records and aggregate them to zone level.

Raw monthly files hold ~3 million trips each. Nothing downstream needs individual trips, so every file is cleaned and
reduced to four small aggregate tables, which are what the repository ships (``data/processed``):

* ``zone_hour``  : trips per zone x role (pickup / dropoff) x service x month x day type x hour
* ``od_month``   : trips, distance, duration, fare and tips per origin-destination pair x service x month
* ``daily``      : trips per service x day (for time-series EDA)
* ``zone_vendor``: pick-ups per zone x service x month x technology vendor (to separate demand from data-supply changes)
* ``quality``    : rows removed per data-quality rule x service x month
* ``fhvhv_zone`` : Uber / Lyft trips per zone for one month (representativeness check only)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import config
from src.data_loader import trip_file

COLUMNS = {
    "yellow": {"tpep_pickup_datetime": "pickup", "tpep_dropoff_datetime": "dropoff"},
    "green": {"lpep_pickup_datetime": "pickup", "lpep_dropoff_datetime": "dropoff"},
}
COMMON = ["VendorID", "PULocationID", "DOLocationID", "trip_distance", "fare_amount", "tip_amount", "payment_type"]
CREDIT_CARD = 1


def read_month(service: str, month: str) -> pd.DataFrame:
    path = trip_file(service, month)
    names = pq.read_schema(path).names
    cols = list(COLUMNS[service]) + COMMON + (["cbd_congestion_fee"] if "cbd_congestion_fee" in names else [])
    df = pq.read_table(path, columns=cols).to_pandas().rename(columns=COLUMNS[service])
    if "cbd_congestion_fee" not in df:
        df["cbd_congestion_fee"] = 0.0
    return df


def clean(df: pd.DataFrame, month: str) -> tuple[pd.DataFrame, dict]:
    """Apply the data-quality rules in order and count the rows each rule removes."""
    removed = {"raw_rows": len(df)}
    start = pd.Timestamp(month + "-01")
    end = start + pd.offsets.MonthBegin(1)
    df = df.assign(duration_min=(df["dropoff"] - df["pickup"]).dt.total_seconds() / 60)

    rules = [
        ("pickup_outside_month", (df["pickup"] >= start) & (df["pickup"] < end)),
        ("unknown_zone", ~df["PULocationID"].isin(config.UNKNOWN_ZONES) & ~df["DOLocationID"].isin(config.UNKNOWN_ZONES)
         & df["PULocationID"].notna() & df["DOLocationID"].notna()),
        ("duration_out_of_range", df["duration_min"].between(config.MIN_DURATION_MIN, config.MAX_DURATION_MIN)),
        ("distance_out_of_range", df["trip_distance"].between(config.MIN_DISTANCE_MI, config.MAX_DISTANCE_MI)),
        ("speed_above_limit", (df["trip_distance"] / (df["duration_min"] / 60)) <= config.MAX_SPEED_MPH),
        ("fare_out_of_range", df["fare_amount"].between(config.MIN_FARE, config.MAX_FARE)),
    ]
    keep = pd.Series(True, index=df.index)
    for name, ok in rules:
        ok = ok.fillna(False)
        removed[name] = int((keep & ~ok).sum())
        keep &= ok
    removed["clean_rows"] = int(keep.sum())
    return df[keep].copy(), removed


def _enrich(df: pd.DataFrame) -> pd.DataFrame:
    df["PULocationID"] = df["PULocationID"].astype("int16")
    df["DOLocationID"] = df["DOLocationID"].astype("int16")
    df["is_card"] = df["payment_type"] == CREDIT_CARD
    df["card_tip"] = np.where(df["is_card"], df["tip_amount"].clip(lower=0), 0.0)
    df["card_fare"] = np.where(df["is_card"], df["fare_amount"], 0.0)
    df["cbd_fee"] = df["cbd_congestion_fee"].fillna(0) > 0
    return df


def aggregate(df: pd.DataFrame, service: str, month: str) -> dict[str, pd.DataFrame]:
    df = _enrich(df)
    out = {}
    parts = []
    for role, zone_col, time_col in [("pickup", "PULocationID", "pickup"), ("dropoff", "DOLocationID", "dropoff")]:
        t = df[time_col]
        g = pd.DataFrame({"zone": df[zone_col], "weekend": t.dt.day_of_week >= 5, "hour": t.dt.hour.astype("int8")})
        z = g.groupby(["zone", "weekend", "hour"], observed=True).size().rename("trips").reset_index()
        z["role"] = role
        parts.append(z)
    zh = pd.concat(parts, ignore_index=True)
    zh["service"], zh["month"] = service, month
    out["zone_hour"] = zh

    od = df.groupby(["PULocationID", "DOLocationID"], observed=True).agg(
        trips=("fare_amount", "size"), distance=("trip_distance", "sum"), duration_min=("duration_min", "sum"),
        fare=("fare_amount", "sum"), card_trips=("is_card", "sum"), card_tip=("card_tip", "sum"),
        card_fare=("card_fare", "sum"), cbd_fee_trips=("cbd_fee", "sum")).reset_index()
    od["service"], od["month"] = service, month
    out["od_month"] = od

    zv = df.groupby(["PULocationID", "VendorID"], observed=True).size().rename("trips").reset_index()
    zv = zv.rename(columns={"PULocationID": "zone", "VendorID": "vendor"})
    zv["service"], zv["month"] = service, month
    out["zone_vendor"] = zv

    daily = df.groupby(df["pickup"].dt.normalize()).size().rename("trips").rename_axis("date").reset_index()
    daily["service"] = service
    out["daily"] = daily
    return out


def fhvhv_zone_counts(month: str = config.FHVHV_MONTH) -> pd.DataFrame:
    path = trip_file("fhvhv", month)
    t = pq.read_table(path, columns=["pickup_datetime", "PULocationID", "DOLocationID"]).to_pandas()
    start = pd.Timestamp(month + "-01")
    t = t[(t["pickup_datetime"] >= start) & (t["pickup_datetime"] < start + pd.offsets.MonthBegin(1))]
    pu = t["PULocationID"].value_counts().rename("fhvhv_pickups")
    do = t["DOLocationID"].value_counts().rename("fhvhv_dropoffs")
    out = pd.concat([pu, do], axis=1).fillna(0).astype(int).rename_axis("zone").reset_index()
    out["month"] = month
    return out[~out["zone"].isin(config.UNKNOWN_ZONES)]


def build_all(months=config.ALL_MONTHS, services=config.SERVICES, verbose: bool = True) -> dict[str, pd.DataFrame]:
    tables = {"zone_hour": [], "od_month": [], "daily": [], "zone_vendor": []}
    quality = []
    for month in months:
        for service in services:
            raw = read_month(service, month)
            cleaned, removed = clean(raw, month)
            quality.append({"service": service, "month": month, **removed})
            for k, v in aggregate(cleaned, service, month).items():
                tables[k].append(v)
            if verbose:
                print(f"{service:6s} {month}: {removed['raw_rows']:>9,} raw -> {removed['clean_rows']:>9,} clean", flush=True)
    out = {k: pd.concat(v, ignore_index=True) for k, v in tables.items()}
    out["daily"] = out["daily"].groupby(["service", "date"], as_index=False)["trips"].sum()
    out["quality"] = pd.DataFrame(quality)
    out["fhvhv_zone"] = fhvhv_zone_counts()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        v.to_parquet(config.PROCESSED_DIR / f"{k}.parquet", index=False)
    return out


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(config.PROCESSED_DIR / f"{name}.parquet")


if __name__ == "__main__":
    build_all()
