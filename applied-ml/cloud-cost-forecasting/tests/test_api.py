import pytest

from src import config


@pytest.fixture(scope="module")
def client(artifacts_available):
    if not artifacts_available:
        pytest.skip("train the models first: python -m src.models.train")
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)


def _payload(clean_df, workload="web-api", days=60, end="2024-10-13"):
    import pandas as pd
    h = clean_df[(clean_df[config.SERIES] == workload) & (clean_df[config.DATE] <= end)].tail(days).copy()
    h[config.DATE] = h[config.DATE].dt.strftime("%Y-%m-%d")
    cols = [config.DATE, config.SERIES, "workload_type", *config.USAGE_COLUMNS, *config.COST_COMPONENTS, config.TARGET]
    return {"records": h[cols].where(pd.notna(h[cols]), None).to_dict(orient="records")}


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_forecast_contract(client, clean_df):
    r = client.post("/forecast?horizon=7", json=_payload(clean_df))
    assert r.status_code == 200
    rows = r.json()
    assert {row["workload"] for row in rows} == {"web-api", "TOTAL"}
    for row in rows:
        assert row["lower"] <= row["forecast"] <= row["upper"]


def test_short_history_is_rejected(client, clean_df):
    assert client.post("/forecast", json=_payload(clean_df, days=10)).status_code == 422


def test_pricing_incident_is_flagged(client, clean_df):
    # E34: data-warehouse billed at a wrong rate from 2024-10-10
    r = client.post("/anomaly/check", json=_payload(clean_df, "data-warehouse", end="2024-10-10")).json()[0]
    assert r["is_anomaly"] and "rate_z" in r["triggered_by"]


def test_invalid_horizon_is_rejected(client, clean_df):
    assert client.post("/forecast?horizon=5", json=_payload(clean_df)).status_code == 422
