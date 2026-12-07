import pandas as pd
import pytest

from src import config
from src.features.build_features import FEATURES, build_features, price_schedule


def test_features_do_not_use_the_future(clean_df):
    """Changing every cost and usage value AFTER the origin must not change any feature at the origin."""
    one = clean_df[clean_df[config.SERIES] == "web-api"].copy()
    origin = pd.Timestamp("2023-06-15")
    base = build_features(one, [7])[7].set_index(config.DATE).loc[origin, FEATURES]
    changed = one.copy()
    future = changed[config.DATE] > origin
    for c in [config.TARGET, *config.COST_COMPONENTS, *config.USAGE_COLUMNS]:
        changed.loc[future, c] = changed.loc[future, c] * 3
    after = build_features(changed, [7])[7].set_index(config.DATE).loc[origin, FEATURES]
    pd.testing.assert_series_equal(base, after)


def test_target_is_the_sum_of_the_next_h_days(clean_df):
    one = clean_df[clean_df[config.SERIES] == "ci-cd"].set_index(config.DATE)
    t = build_features(clean_df[clean_df[config.SERIES] == "ci-cd"], [7])[7].set_index(config.DATE)
    origin = pd.Timestamp("2023-03-10")
    expected = one.loc[origin + pd.Timedelta(days=1): origin + pd.Timedelta(days=7), config.TARGET].sum()
    assert abs(t.loc[origin, "target"] - expected) < 1e-6


def test_known_price_changes_are_in_the_schedule():
    d = pd.to_datetime(["2023-06-30", "2023-07-01"])
    p = price_schedule(d, "web-api")["compute_price_idx"].to_numpy()
    assert p[1] / p[0] == pytest.approx(1 - config.SAVINGS_PLAN_DISCOUNT)
