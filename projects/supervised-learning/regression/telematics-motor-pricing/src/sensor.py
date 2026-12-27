"""From raw 1 Hz sensor data to the rating variables the tariff uses.

A telematics tariff never sees raw signals. A device or smartphone app records speed every second;
the insurer turns it into a few rating variables per driver (kilometres, share of rush-hour
driving, harsh brakes per 1,000 km). This module does that on POLIDriving (Marcillo et al. 2024,
real OBD-II trips in Quito), with the same event definition as
the claims portfolio: a speed change of at least 8 mph (12.9 km/h) within one second.
"""

from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import chi2

from src import settings as cfg


def _files() -> list[str]:
    return sorted({f"{stem}_pre.csv" for stem, *_ in cfg.SENSOR_TRIPS.values()})


def download(force: bool = False) -> None:
    """Fetch the pinned raw trip files from GitHub into data/raw/polidriving."""
    base = f"https://raw.githubusercontent.com/{cfg.SENSOR_REPO}/{cfg.SENSOR_COMMIT}/"
    for rel in _files():
        dest = cfg.SENSOR_DIR / rel
        if dest.exists() and not force:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(base + rel, dest)


def available() -> bool:
    return all((cfg.SENSOR_DIR / f).exists() for f in _files())


def load_trips() -> pd.DataFrame:
    """One row per second: trip, driver, date, hour of day and speed (km/h)."""
    frames = []
    for trip_id, (stem, id_driver, driver, date) in cfg.SENSOR_TRIPS.items():
        raw = pd.read_csv(cfg.SENSOR_DIR / f"{stem}_pre.csv", index_col=0).reset_index(drop=True)
        if id_driver is not None:
            raw = raw[raw["id_driver"] == id_driver].reset_index(drop=True)
        if "observation_hour" not in raw and "time" in raw:
            raw["observation_hour"] = pd.to_datetime(raw["time"], format="%H:%M:%S").dt.hour
        frames.append(
            pd.DataFrame(
                {
                    "trip_id": trip_id,
                    "driver": driver,
                    "date": pd.Timestamp(date),
                    "second": np.arange(len(raw)),
                    "hour": raw["observation_hour"].astype(int),
                    "speed_kmh": raw["speed"].astype(float),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def harsh_events(
    speed_kmh, threshold: float = cfg.HARSH_KMH_PER_S
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean arrays marking the first second of each harsh brake and each harsh acceleration."""
    dv = np.diff(np.asarray(speed_kmh, float), prepend=np.nan)
    brake, accel = dv <= -threshold, dv >= threshold
    onset = lambda x: x & ~np.r_[False, x[:-1]]  # noqa: E731  (consecutive seconds count as one event)
    return onset(brake), onset(accel)


def poisson_rate_ci(events: int, exposure: float, level: float = 0.95) -> tuple[float, float]:
    """Exact (Garwood) confidence interval for a Poisson rate."""
    a = 1 - level
    lo = chi2.ppf(a / 2, 2 * events) / 2 if events > 0 else 0.0
    hi = chi2.ppf(1 - a / 2, 2 * events + 2) / 2
    return lo / exposure, hi / exposure


def km_for_credibility(events_per_km: float, precision: float = 0.25, z: float = 1.96) -> float:
    """Kilometres needed before a driver's event rate is known within ±precision
    (limited-fluctuation credibility).

    A Poisson count is within ±p of its mean with probability 95 % once it has (z / p)^2 expected
    events.
    """
    return (z / precision) ** 2 / events_per_km if events_per_km > 0 else np.inf


def driver_rating_variables(trips: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-second data into one row of rating variables per driver."""
    rows = []
    for driver, d in trips.groupby("driver"):
        brakes = accels = 0
        for _, t in d.groupby("trip_id"):
            b, a = harsh_events(t.speed_kmh)
            brakes, accels = brakes + int(b.sum()), accels + int(a.sum())
        km_sec = d.speed_kmh / 3600  # km driven in each second
        km = float(km_sec.sum())
        lo, hi = poisson_rate_ci(brakes, km / 1000)
        rows.append(
            {
                "driver": driver,
                "trips": d.trip_id.nunique(),
                "hours": len(d) / 3600,
                "km": km,
                "harsh_brakes": brakes,
                "harsh_accels": accels,
                "brakes_per_1000km": brakes / km * 1000,
                "brakes_per_1000km_ci_low": lo,
                "brakes_per_1000km_ci_high": hi,
                "accels_per_1000km": accels / km * 1000,
                # the portfolio's units: events per 1,000 miles
                "brake_08miles": brakes / km * 1000 * cfg.MILES_TO_KM,
                "accel_08miles": accels / km * 1000 * cfg.MILES_TO_KM,
                "pct_drive_rush_am": float(km_sec[d.hour.isin(cfg.RUSH_AM_HOURS)].sum() / km),
                "pct_drive_rush_pm": float(km_sec[d.hour.isin(cfg.RUSH_PM_HOURS)].sum() / km),
                "pct_drive_wkend": float(km_sec[d.date.dt.dayofweek >= 5].sum() / km),
                "km_for_credibility_25pct": km_for_credibility(brakes / km) if brakes else np.inf,
            }
        )
    return pd.DataFrame(rows).set_index("driver")
