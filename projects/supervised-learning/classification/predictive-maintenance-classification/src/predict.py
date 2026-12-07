"""Inference helpers used by the app and tests."""
from __future__ import annotations

import joblib
import pandas as pd

from src import config
from src.features import add_engineered_features


def load_artifact(path=config.FINAL_MODEL_PATH) -> dict:
    """Artifact = {'model': fitted pipeline, 'threshold': float, 'metadata': dict}."""
    return joblib.load(path)


def risk_level(prob: float) -> str:
    if prob >= config.RISK_BANDS["high"]:
        return "HIGH"
    if prob >= config.RISK_BANDS["low"]:
        return "MEDIUM"
    return "LOW"


def predict_failure(records: pd.DataFrame | dict, artifact: dict | None = None) -> pd.DataFrame:
    artifact = artifact or load_artifact()
    df = pd.DataFrame([records]) if isinstance(records, dict) else records.copy()
    X = add_engineered_features(df)[config.MODEL_FEATURES]
    prob = artifact["model"].predict_proba(X)[:, 1]
    out = df.copy()
    out["failure_probability"] = prob
    out["alert"] = (prob >= artifact["threshold"]).astype(int)
    out["risk_level"] = [risk_level(p) for p in prob]
    return out
