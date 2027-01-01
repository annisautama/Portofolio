import json
import re

import numpy as np
import pandas as pd

from src import config, forecasting as fc, positioning as ps, ridehail as rh


def _trips():
    req = pd.to_datetime(["2024-03-01 08:00", "2024-03-01 08:30", "2024-03-01 09:10", "2024-02-29 23:50",
                          "2024-03-01 10:00"])
    return pd.DataFrame({
        "hvfhs_license_num": ["HV0003", "HV0005", "HV0003", "HV0003", "HV0003"],
        "request_datetime": req,
        "on_scene_datetime": req + pd.to_timedelta([3, np.nan, 9, 2, 2], unit="min"),
        "pickup_datetime": req + pd.to_timedelta([4, 12, 10, 3, 3], unit="min"),
        "dropoff_datetime": req + pd.to_timedelta([24, 40, 30, 20, 20], unit="min"),
        "PULocationID": [79, 79, 132, 79, 264], "DOLocationID": [161, 132, 79, 161, 79],
        "trip_miles": [2.0, 15.0, 16.0, 2.0, 2.0], "trip_time": [1200, 1680, 1200, 1020, 1020],
        "base_passenger_fare": [20.0, 60.0, 65.0, 18.0, 18.0], "driver_pay": [15.0, 45.0, 50.0, 14.0, 14.0]})


def test_clean_keeps_month_and_known_zones():
    kept = rh.clean(_trips(), "2024-03")
    assert len(kept) == 3   # drops the February request and the unknown zone 264


def test_aggregate_month_counts_waits_and_supply():
    agg = rh.aggregate_month(rh.clean(_trips(), "2024-03")).set_index(["zone", "hour"])
    z79 = agg.loc[(79, 8)]
    assert z79.pickups == 2 and z79.uber_pickups == 1
    assert z79.wait_n == 2 and np.isclose(z79.wait_sum, 16) and z79.long_wait == 1
    assert z79.eta_n == 1 and z79.long_eta == 0          # Lyft reports no arrival time
    assert agg.loc[(132, 9)].long_eta == 1               # 9 minutes > 8
    assert agg.dropoffs.sum() == 3


def test_forecast_features_use_only_the_past():
    stamps = pd.date_range("2024-01-01", periods=24 * 40, freq="h")
    panel = pd.DataFrame({"zone": 1, "ts": stamps, "y": np.arange(len(stamps), dtype=float)})
    f = fc.add_features(panel, pd.Series({1: "Manhattan Core"})).set_index("ts")
    row = f.iloc[-1]
    t = f.index[-1]
    assert row.lag_24 == row.y - 24 and row.lag_168 == row.y - 168
    assert row.same_hour_4w == np.mean([row.y - 168 * k for k in range(1, 5)])
    yesterday = panel[panel.ts.dt.normalize() == t.normalize() - pd.Timedelta(days=1)].y.sum()
    assert row.yesterday_total == yesterday


def test_recommend_moves_only_when_clearly_better():
    ts = pd.Timestamp("2024-11-01 18:00")
    df = pd.DataFrame({"zone": [1, 2, 3], "ts": ts, "score": [1.0, 1.2, 0.5]})
    adj = pd.DataFrame({"zone_a": [1, 1], "zone_b": [2, 3]})
    free = ps.recommend(df, adj, "score", 0.0).set_index("zone").target
    strict = ps.recommend(df, adj, "score", 0.25).set_index("zone").target
    assert free[1] == 2 and strict[1] == 1      # +20 % is not enough under the 25 % rule
    assert strict[3] == 1                       # zone 3 (0.5) moves to zone 1 (1.0)


def test_driver_app_embeds_current_tables():
    html = (config.ROOT / "app" / "driver_app.html").read_text()
    data = json.loads(re.search(r"const D = (\{.*?\});\n", html, re.S).group(1))
    ww = pd.read_csv(config.TABLES_DIR / "where_to_wait.csv")
    assert set(map(int, data["table"])) == set(ww.zone)
    row = ww[(ww.zone == 79) & (ww.weekend == 0) & (ww.hour == 18)].iloc[0]
    assert np.isclose(data["table"]["79"]["s0"][18], row.score, atol=1e-3)
    assert data["min_gain"] == ps.MIN_GAIN


def test_committed_ridehail_tables_are_consistent():
    hourly, profile = rh.load_hourly(), rh.load_profile()
    assert hourly.pickups.sum() == profile.pickups.sum()
    assert (profile.days > 0).all() and profile.days.max() <= 23
