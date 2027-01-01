import pandas as pd
import pytest

from src import config
from src.predict import load_artifact, predict_failure, risk_level
from src.threshold import expected_cost, optimal_threshold

HEALTHY = {"Type": "M", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0,
           "Rotational speed [rpm]": 1500, "Torque [Nm]": 40.0, "Tool wear [min]": 50}
# Mechanical power ~1.1 kW: far below the safe band -> power failure regime.
OVERSPEED = {"Type": "H", "Air temperature [K]": 298.5, "Process temperature [K]": 309.0,
             "Rotational speed [rpm]": 2600, "Torque [Nm]": 4.0, "Tool wear [min]": 30}


@pytest.fixture(scope="module")
def artifact():
    if not config.FINAL_MODEL_PATH.exists():
        pytest.skip("model artifact not trained")
    return load_artifact()


def test_output_contract(artifact):
    out = predict_failure(pd.DataFrame([HEALTHY, OVERSPEED]), artifact)
    assert {"failure_probability", "alert", "risk_level"} <= set(out.columns)
    assert out["failure_probability"].between(0, 1).all()


def test_physics_sanity(artifact):
    out = predict_failure(pd.DataFrame([HEALTHY, OVERSPEED]), artifact)
    assert out.loc[0, "failure_probability"] < 0.05
    assert out.loc[1, "failure_probability"] > 0.5


def test_risk_bands():
    assert risk_level(0.1) == "LOW"
    assert risk_level(0.5) == "MEDIUM"
    assert risk_level(0.9) == "HIGH"


def test_cost_threshold_prefers_recall_when_misses_are_expensive():
    y = [0, 0, 0, 0, 1, 1]
    p = [0.05, 0.1, 0.2, 0.3, 0.25, 0.9]
    assert optimal_threshold(y, p, c_fn=10_000, c_fp=100, c_tp=0) <= 0.25
    assert expected_cost(y, p, 0.99, c_fn=1, c_fp=0, c_tp=0) == 2
