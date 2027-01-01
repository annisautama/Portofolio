import numpy as np
import pandas as pd

from src import config
from src.models import intervals
from src.models.anomaly import _robust_z, evaluate_alerts
from src.models.evaluate import regression_metrics


def test_conformal_interval_reaches_its_level():
    rng = np.random.default_rng(0)
    pred = rng.uniform(100, 200, 4000)
    actual = pred * np.exp(rng.normal(0, 0.1, 4000))
    df = pd.DataFrame({config.DATE: pd.date_range("2020-01-01", periods=4000), "target": actual, "pred": pred})
    cal, ev = df.iloc[:2000], df.iloc[2000:]
    lo, hi = intervals.apply_conformal(ev["pred"], None, intervals.fit_conformal(cal))
    coverage = np.mean((ev["target"] >= lo) & (ev["target"] <= hi))
    assert 0.87 < coverage < 0.93


def test_metrics_on_a_perfect_forecast():
    y = np.array([10.0, 20.0, 30.0])
    m = regression_metrics(y, y, naive_mae=1.0)
    assert m["WAPE"] == 0 and m["R2"] == 1 and m["MASE"] == 0


def test_robust_z_flags_a_spike():
    s = pd.Series(np.r_[np.full(40, 100.0) + np.random.default_rng(1).normal(0, 2, 40), 160.0])
    assert _robust_z(np.log(s)).iloc[-1] > 10


def test_event_counts_as_detected_once_any_day_alerts():
    d = pd.date_range("2024-01-01", periods=10)
    scores = pd.DataFrame({config.DATE: d, "event_id": [None] * 4 + ["E1"] * 3 + [None] * 3,
                           "is_anomaly": [False] * 4 + [True] * 3 + [False] * 3,
                           "excess_cost": [0] * 4 + [100.0] * 3 + [0] * 3})
    events = pd.DataFrame({"event_id": ["E1"], "start": [d[4]], "excess_cost": [300.0]})
    flags = pd.Series([False] * 5 + [True] + [False] * 4)
    r = evaluate_alerts(scores, flags, events, "2024-01-01", "2024-01-10")
    assert r["events_detected"] == 1 and r["median_delay_days"] == 1
    assert r["excess_cost_avoidable"] == 100.0   # only the day after the first alert
