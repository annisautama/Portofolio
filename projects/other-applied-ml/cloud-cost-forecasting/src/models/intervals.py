"""Prediction intervals.

Split conformal on multiplicative residuals, log(actual / forecast), taken from out-of-fold backtest predictions:
  * global     one residual distribution for every workload
  * Mondrian   one per workload (ml-training is far more volatile than storage)
  * total      on the company-level sum, where errors of different workloads partly cancel
Quantile regression (LightGBM, pinball loss) is the comparison method.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src import config


def _bounds(log_resid: np.ndarray, level: float) -> tuple[float, float]:
    a = 1 - level
    n = len(log_resid)
    # finite-sample correction of split conformal
    q_lo = max(0.0, np.floor((n + 1) * a / 2) / n)
    q_hi = min(1.0, np.ceil((n + 1) * (1 - a / 2)) / n)
    return float(np.quantile(log_resid, q_lo)), float(np.quantile(log_resid, q_hi))


def fit_conformal(oof: pd.DataFrame, level: float = config.INTERVAL_LEVEL, by_workload: bool = False,
                  total: bool = False, pred_col: str = "pred", recent_months: int | None = None) -> dict:
    """Residual quantiles from out-of-fold predictions. `recent_months` keeps only the latest folds."""
    d = oof
    if recent_months:
        d = d[d[config.DATE] >= d[config.DATE].max() - pd.DateOffset(months=recent_months)]
    if total:
        d = d.groupby(config.DATE)[["target", pred_col]].sum().reset_index()
        return {"__total__": _bounds(np.log(d["target"] / d[pred_col]).to_numpy(), level), "level": level}
    out = {"level": level, "__global__": _bounds(np.log(d["target"] / d[pred_col]).to_numpy(), level)}
    if by_workload:
        for w, g in d.groupby(config.SERIES):
            out[w] = _bounds(np.log(g["target"] / g[pred_col]).to_numpy(), level)
    return out


def apply_conformal(pred: np.ndarray, workloads: pd.Series | None, cal: dict) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred, float)
    if "__total__" in cal:
        lo, hi = cal["__total__"]
        return pred * np.exp(lo), pred * np.exp(hi)
    keys = workloads.to_numpy() if workloads is not None else np.array(["__global__"] * len(pred))
    lo = np.array([cal.get(k, cal["__global__"])[0] for k in keys])
    hi = np.array([cal.get(k, cal["__global__"])[1] for k in keys])
    return pred * np.exp(lo), pred * np.exp(hi)


def quantile_models(level: float = config.INTERVAL_LEVEL) -> dict:
    a = 1 - level
    common = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, n_jobs=4, random_state=config.RANDOM_STATE, verbose=-1)
    return {"lo": LGBMRegressor(objective="quantile", alpha=a / 2, **common),
            "hi": LGBMRegressor(objective="quantile", alpha=1 - a / 2, **common)}
