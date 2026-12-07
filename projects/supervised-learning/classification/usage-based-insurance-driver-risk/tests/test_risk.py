import numpy as np
import pandas as pd

from src.data_loader import find_duplicate_trips
from src.evaluate import multiclass_metrics, trip_scores
from src.risk import average_cost, cost_sensitive_labels, ubi_tier, underestimation_rate


def test_cost_sensitive_rule_prefers_higher_risk_when_uncertain():
    p = np.array([[0.40, 0.10, 0.45, 0.05]])
    assert p.argmax(1)[0] == 2
    assert cost_sensitive_labels(p)[0] >= 2
    p_low = np.array([[0.55, 0.45, 0.0, 0.0]])
    assert cost_sensitive_labels(p_low)[0] == 1  # under-estimating Medium costs 3x over-estimating Low


def test_costs_and_underestimation():
    y = np.array([3, 2, 0])
    assert average_cost(y, y) == 0
    assert underestimation_rate(y, np.array([0, 2, 0])) == 0.5


def test_tiers():
    assert ubi_tier(5) == "Preferred"
    assert ubi_tier(20) == "Standard"
    assert ubi_tier(40) == "Watch"
    assert ubi_tier(80) == "Intervention"


def test_trip_scores_range():
    p = np.array([[1, 0, 0, 0], [0, 0, 0, 1]], dtype=float)
    ts = trip_scores(["a", "b"], p)
    assert ts.loc["a", "risk_score"] == 0 and ts.loc["b", "risk_score"] == 100


def test_metrics_handle_missing_classes():
    y = np.array([0, 0, 1])
    p = np.array([[0.9, 0.1, 0, 0], [0.8, 0.2, 0, 0], [0.3, 0.7, 0, 0]])
    m = multiclass_metrics(y, p)
    assert 0 <= m["macro_f1"] <= 1 and m["log_loss"] > 0


def test_duplicate_trip_detection(synthetic_trip):
    df = pd.concat([synthetic_trip, synthetic_trip.assign(trip_id="copy")], ignore_index=True)
    assert find_duplicate_trips(df) == [("copy", "t1")]
