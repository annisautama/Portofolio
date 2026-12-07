"""Forecast metrics, at workload level and at total (company) level."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600", "#e0457b", "#2bb3c0", "#8a8f98"]
PALETTE = {"actual": "#1f2933", "forecast": "#257de0", "baseline": "#9aa5b1", "interval": "#b9d5f5",
           "anomaly": "#f47230", "accent": "#f47230", "good": "#00a07f"}


def regression_metrics(y: np.ndarray, pred: np.ndarray, naive_mae: float | None = None) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = pred - y
    mae = np.mean(np.abs(err))
    out = {
        "MAE": mae,
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(np.abs(err) / np.abs(y)) * 100),
        "WAPE": float(np.sum(np.abs(err)) / np.sum(np.abs(y)) * 100),
        "Bias": float(np.sum(err) / np.sum(y) * 100),
        "R2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
    }
    if naive_mae is not None:
        out["MASE"] = float(mae / naive_mae)
    out["MAE"] = float(mae)
    return out


def to_total(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Sum workload-level forecasts into the company total per origin date."""
    return df.groupby(config.DATE)[list(dict.fromkeys(cols))].sum().reset_index()


def evaluate_frame(df: pd.DataFrame, pred_col: str, naive_col: str = "pred_seasonal_naive") -> dict:
    """Metrics at workload level and total level for one prediction column."""
    w = regression_metrics(df["target"], df[pred_col], np.mean(np.abs(df[naive_col] - df["target"])))
    tot = to_total(df, ["target", pred_col, naive_col])
    t = regression_metrics(tot["target"], tot[pred_col], np.mean(np.abs(tot[naive_col] - tot["target"])))
    return {**{f"workload_{k}": v for k, v in w.items()}, **{f"total_{k}": v for k, v in t.items()}}


def interval_metrics(y, lo, hi, level: float = config.INTERVAL_LEVEL) -> dict:
    y, lo, hi = map(lambda a: np.asarray(a, float), (y, lo, hi))
    alpha = 1 - level
    width = hi - lo
    # Winkler / interval score: width plus a penalty for every miss (lower is better)
    score = width + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)
    return {"coverage": float(np.mean((y >= lo) & (y <= hi)) * 100),
            "mean_width_pct": float(np.mean(width / ((hi + lo) / 2)) * 100),
            "interval_score": float(np.mean(score))}


def set_style() -> None:
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "axes.titleweight": "bold", "axes.titlesize": 12, "axes.labelsize": 10, "font.size": 10,
        "axes.prop_cycle": plt.cycler(color=SERIES_COLORS), "legend.frameon": False,
    })
