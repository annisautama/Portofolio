import pandas as pd

from src import config
from src.features import day_counts
from src.preprocessing import clean, load


def _trip(**kw):
    base = {"pickup": pd.Timestamp("2024-03-05 08:00"), "dropoff": pd.Timestamp("2024-03-05 08:20"),
            "PULocationID": 161, "DOLocationID": 237, "trip_distance": 2.0, "fare_amount": 15.0}
    base.update(kw)
    return base


def test_cleaning_rules_remove_implausible_trips():
    df = pd.DataFrame([
        _trip(),                                                   # valid
        _trip(pickup=pd.Timestamp("2024-02-28 08:00")),            # outside month
        _trip(PULocationID=264),                                   # unknown zone
        _trip(dropoff=pd.Timestamp("2024-03-05 08:00:30")),        # 30 seconds
        _trip(trip_distance=0.0),                                  # zero distance
        _trip(trip_distance=60.0),                                 # 180 mph
        _trip(fare_amount=-5.0),                                   # refund
    ])
    out, removed = clean(df, "2024-03")
    assert len(out) == 1
    assert removed["clean_rows"] == 1 and removed["raw_rows"] == 7
    assert sum(v for k, v in removed.items() if k not in ("raw_rows", "clean_rows")) == 6


def test_day_counts_2024():
    weekdays, weekend = day_counts(config.ANALYSIS_MONTHS)
    assert weekdays + weekend == 366 and weekend == 104


def test_processed_tables_cover_all_months():
    zh = load("zone_hour")
    assert set(config.ALL_MONTHS) <= set(zh["month"])
    q = load("quality")
    assert (q["clean_rows"] <= q["raw_rows"]).all()
