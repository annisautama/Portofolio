"""Raw sensor data to rating variables: harsh-event detection, exposure, credibility."""

import numpy as np
import pandas as pd
import pytest

from src import sensor as sen
from src import settings as cfg


def test_harsh_events_counted_once_per_episode():
    speed = [
        50,
        50,
        35,
        20,
        20,
        20,
        40,
        40,
    ]  # two seconds of -15 km/h/s = one braking episode; one +20
    brake, accel = sen.harsh_events(speed)
    assert brake.sum() == 1 and accel.sum() == 1


def test_threshold_matches_portfolio_definition():
    assert cfg.HARSH_KMH_PER_S == pytest.approx(12.87, abs=0.01)  # 8 mph per second


def test_driver_variables_units():
    n = 3600
    trips = pd.DataFrame(
        {
            "trip_id": "t",
            "driver": "d",
            "date": pd.Timestamp("2024-02-10"),  # a Saturday
            "second": np.arange(n),
            "hour": 8,
            "speed_kmh": 60.0,
        }
    )
    trips.loc[1000, "speed_kmh"] = 40.0  # one harsh brake (and one harsh acceleration back)
    v = sen.driver_rating_variables(trips).loc["d"]
    assert v.km == pytest.approx(60, rel=0.01)
    assert v.harsh_brakes == 1 and v.brakes_per_1000km == pytest.approx(1000 / v.km)
    assert v.brake_08miles == pytest.approx(v.brakes_per_1000km * cfg.MILES_TO_KM)
    assert v.pct_drive_rush_am == pytest.approx(1.0) and v.pct_drive_wkend == pytest.approx(1.0)


def test_credibility_needs_more_km_for_rarer_events():
    assert sen.km_for_credibility(0.01) > sen.km_for_credibility(0.02)
    lo, hi = sen.poisson_rate_ci(10, 1.0)
    assert lo < 10 < hi
