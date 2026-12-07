import numpy as np
import pandas as pd

from src import config
from src.features import add_engineered_features


def test_all_engineered_features_present(synthetic_trip):
    out = add_engineered_features(synthetic_trip)
    assert set(config.ENGINEERED_FEATURES) <= set(out.columns)
    assert not out[config.ENGINEERED_FEATURES].drop(columns=["speed_ratio"]).isna().any().any()


def test_features_are_causal(synthetic_trip):
    """Changing the future must not change any feature value in the past."""
    base = add_engineered_features(synthetic_trip)
    changed = synthetic_trip.copy()
    changed.loc[changed.second >= 60, ["speed", "acceleration", "heart_rate", "rpm"]] *= 3
    after = add_engineered_features(changed)
    past = base.second < 60
    pd.testing.assert_frame_equal(base.loc[past, config.ENGINEERED_FEATURES], after.loc[past, config.ENGINEERED_FEATURES])


def test_speeding_definitions(synthetic_trip):
    out = add_engineered_features(synthetic_trip)
    fast = out[out.speed > out.design_speed]
    assert (fast.over_limit_kmh > 0).all()
    assert np.allclose(out.speed_ratio, out.speed / out.design_speed)
    assert (out.is_night == 1).all()


def test_trips_do_not_mix(synthetic_trip):
    two = pd.concat([synthetic_trip, synthetic_trip.assign(trip_id="t2", speed=0.0)], ignore_index=True)
    out = add_engineered_features(two)
    assert (out.loc[out.trip_id == "t2", "speed_max_30s"] == 0).all()
