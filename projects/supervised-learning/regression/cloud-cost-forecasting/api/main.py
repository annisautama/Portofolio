"""REST API for cloud cost forecasts and anomaly checks.

Run:  uvicorn api.main:app --reload      then open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src import config
from src.data.validate import load_clean
from src.predict import check_anomalies, forecast, load_artifacts, validate_history

app = FastAPI(title="Cloud Cost Forecasting API", version="1.0.0",
              description="Forecast cloud spend per workload with 90% prediction intervals, and flag cost anomalies.")


class UsageRecord(BaseModel):
    date: str
    workload: str
    workload_type: str
    cpu_utilization: float | None = None
    memory_utilization: float | None = None
    storage_gb: float
    network_gb: float | None = None
    instance_count: int
    deployment_count: int = 0
    compute_cost: float
    storage_cost: float
    network_cost: float
    other_cost: float
    daily_cloud_cost: float


class HistoryRequest(BaseModel):
    records: list[UsageRecord] = Field(..., description="At least 35 consecutive days per workload, oldest first.")


def _check_horizon(horizon: int) -> None:
    if horizon not in config.HORIZONS:
        raise HTTPException(status_code=422, detail=f"horizon must be one of {config.HORIZONS}")


def _frame(req: HistoryRequest) -> pd.DataFrame:
    df = pd.DataFrame([r.model_dump() for r in req.records])
    df["date"] = pd.to_datetime(df["date"])
    try:
        validate_history(df)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return df.sort_values(["workload", "date"]).reset_index(drop=True)


@app.get("/health")
def health() -> dict:
    forecaster, _ = load_artifacts()
    return {"status": "ok", "model": forecaster["metadata"]["model"], "train_end": forecaster["metadata"]["train_end"]}


@app.get("/workloads")
def workloads() -> list[dict]:
    return [{"workload": w, "workload_type": p["workload_type"], "instance_type": p["instance_type"]}
            for w, p in config.WORKLOADS.items()]


@app.get("/forecast/latest")
def forecast_latest(horizon: int = Query(7, description="1, 7 or 30 days"), workload: str = Query("TOTAL")) -> dict:
    """Forecast from the last day of the bundled dataset (demo endpoint)."""
    _check_horizon(horizon)
    out = forecast(load_clean(), [horizon])
    row = out[out["workload"] == workload]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"unknown workload {workload}")
    return row.iloc[0].to_dict()


@app.post("/forecast")
def forecast_history(req: HistoryRequest, horizon: int = Query(7, description="1, 7 or 30 days")) -> list[dict]:
    """Forecast the next `horizon` days from a usage history you send."""
    _check_horizon(horizon)
    return forecast(_frame(req), [horizon]).to_dict(orient="records")


@app.post("/anomaly/check")
def anomaly_check(req: HistoryRequest) -> list[dict]:
    """Is the LAST day of each workload's history an anomaly? Returns scores and likely drivers."""
    return check_anomalies(_frame(req))
