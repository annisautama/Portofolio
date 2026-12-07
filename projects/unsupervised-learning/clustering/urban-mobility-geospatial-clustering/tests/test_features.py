import numpy as np

from src.features import FEATURES


def test_shares_are_valid(features):
    shares = [f for f in FEATURES if f.endswith("_share") and f != "net_inflow"]
    e = features[features["eligible"]]
    assert ((e[shares] >= 0) & (e[shares] <= 1)).all().all()
    assert e["net_inflow"].between(-1, 1).all()
    assert e["destination_diversity"].between(0, 1).all()


def test_eligibility_threshold(features):
    assert (features.loc[features["eligible"], "daily_trips"] >= 5).all()
    assert features.loc[features["eligible"], FEATURES].notna().all().all()


def test_no_location_features():
    banned = {"lat", "lon", "latitude", "longitude", "borough", "x", "y"}
    assert not banned & set(FEATURES)


def test_airports_are_long_distance(features):
    assert features.loc[132, "avg_distance_mi"] > 3 * np.median(features["avg_distance_mi"].dropna()) / 2
