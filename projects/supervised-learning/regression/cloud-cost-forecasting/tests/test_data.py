import numpy as np

from src import config
from src.data.generate_data import generate
from src.data.validate import validate


def test_generator_is_deterministic():
    a, ea = generate(seed=7)
    b, eb = generate(seed=7)
    assert a[config.TARGET].equals(b[config.TARGET])
    assert ea["excess_cost"].equals(eb["excess_cost"])


def test_validation_finds_injected_quality_issues(raw):
    report = validate(raw)
    assert report["duplicate_keys"] == 3 * len(config.WORKLOADS)   # one re-ingested 3-day export
    assert report["negative_costs"] == 0
    assert report["component_sum_mismatch"] == 0
    assert "cpu_utilization" in report["missing_values"]


def test_clean_gives_one_row_per_workload_day(clean_df):
    assert not clean_df.duplicated([config.SERIES, config.DATE]).any()
    days = clean_df.groupby(config.SERIES)[config.DATE].nunique()
    assert (days == days.iloc[0]).all()


def test_excess_cost_only_on_incident_days(clean_df):
    normal = clean_df[~clean_df["is_anomaly"]]
    assert np.allclose(normal["excess_cost"], 0)
    assert (clean_df.loc[clean_df["is_anomaly"], "excess_cost"] >= 0).all()
