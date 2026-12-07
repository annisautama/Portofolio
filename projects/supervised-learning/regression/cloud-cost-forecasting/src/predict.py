"""Inference: forecasts with intervals, and anomaly checks, from a raw usage history."""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src import config
from src.features.build_features import build_features
from src.models import intervals
from src.models.anomaly import score_day
from src.models.train import predict_cost

MIN_HISTORY_DAYS = 35


@lru_cache(maxsize=1)
def load_artifacts() -> tuple[dict, dict]:
    return joblib.load(config.FORECASTER_PATH), joblib.load(config.ANOMALY_PATH)


def _latest_features(history: pd.DataFrame, horizons: list[int]) -> dict[int, pd.DataFrame]:
    tables = build_features(history, horizons)
    return {h: t.sort_values(config.DATE).groupby(config.SERIES).tail(1) for h, t in tables.items()}


def forecast(history: pd.DataFrame, horizons: list[int] = config.HORIZONS, artifact: dict | None = None) -> pd.DataFrame:
    """Forecast cost for the next h days after the last date of `history`, per workload and in total."""
    artifact = artifact or load_artifacts()[0]
    rows = []
    for h, X in _latest_features(history, horizons).items():
        hz = artifact["horizons"][h]
        ml = predict_cost(hz["model"], X, hz["target"])
        rr = h * X["rolling_mean_28"].to_numpy()
        use_ml = hz["production_method"] == "ml"
        point = ml if use_ml else rr
        cal = hz["conformal"] if use_ml else hz["conformal_run_rate"]
        lo, hi = intervals.apply_conformal(point, X[config.SERIES], cal)
        part = pd.DataFrame({"workload": X[config.SERIES].to_numpy(), "origin_date": X[config.DATE].dt.date.astype(str).to_numpy(),
                             "horizon_days": h, "method": hz["production_method"], "forecast": point,
                             "lower": lo, "upper": hi, "ml_forecast": ml, "run_rate": rr})
        tot_cal = hz["conformal_total"] if use_ml else hz["conformal_run_rate_total"]
        tlo, thi = intervals.apply_conformal(np.array([point.sum()]), None, tot_cal)
        total = {"workload": "TOTAL", "origin_date": part["origin_date"].max(), "horizon_days": h,
                 "method": hz["production_method"], "forecast": point.sum(), "lower": tlo[0], "upper": thi[0],
                 "ml_forecast": ml.sum(), "run_rate": rr.sum()}
        rows.append(pd.concat([part, pd.DataFrame([total])], ignore_index=True))
    out = pd.concat(rows, ignore_index=True)
    for c in ["forecast", "lower", "upper", "ml_forecast", "run_rate"]:
        out[c] = out[c].astype(float).round(2)
    return out


def check_anomalies(history: pd.DataFrame, artifacts: tuple[dict, dict] | None = None) -> list[dict]:
    """Check the last day of each workload in `history` against the expected cost."""
    forecaster, detector = artifacts or load_artifacts()
    results = []
    for w, g in history.groupby(config.SERIES):
        g = g.sort_values(config.DATE)
        # the expected cost of the last day comes from the 1-day model at the previous day's origin
        X = _latest_features(g.iloc[:-1], [1])[1]
        hz = forecaster["horizons"][1]
        expected = float(predict_cost(hz["model"], X, hz["target"])[0])
        results.append(score_day(g, expected, detector))
    return results


def validate_history(history: pd.DataFrame) -> None:
    missing = set(["date", "workload", "workload_type", config.TARGET] + config.USAGE_COLUMNS + config.COST_COMPONENTS) - set(history.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    unknown = set(history[config.SERIES]) - set(config.WORKLOADS)
    if unknown:
        raise ValueError(f"unknown workloads: {sorted(unknown)}")
    short = history.groupby(config.SERIES)[config.DATE].nunique()
    if (short < MIN_HISTORY_DAYS).any():
        raise ValueError(f"need at least {MIN_HISTORY_DAYS} days of history per workload")
