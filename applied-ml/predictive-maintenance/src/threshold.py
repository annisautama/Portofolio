"""Business-cost-driven decision threshold selection."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src import config


def expected_cost(y_true, y_prob, threshold, c_fn=None, c_fp=None, c_tp=None) -> float:
    c_fn = config.COST_FALSE_NEGATIVE if c_fn is None else c_fn
    c_fp = config.COST_FALSE_POSITIVE if c_fp is None else c_fp
    c_tp = config.COST_TRUE_POSITIVE if c_tp is None else c_tp
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fn * c_fn + fp * c_fp + tp * c_tp)


def threshold_sweep(y_true, y_prob, thresholds=None, **costs) -> pd.DataFrame:
    thresholds = np.round(np.arange(0.02, 0.99, 0.01), 2) if thresholds is None else thresholds
    rows = []
    y_true = np.asarray(y_true)
    for t in thresholds:
        y_pred = (np.asarray(y_prob) >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": float(t),
                "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                "precision": tp / (tp + fp) if (tp + fp) else np.nan,
                "recall": tp / (tp + fn) if (tp + fn) else np.nan,
                "alerts": int(tp + fp),
                "cost": expected_cost(y_true, y_prob, t, **costs),
            }
        )
    return pd.DataFrame(rows)


def optimal_threshold(y_true, y_prob, **costs) -> float:
    sweep = threshold_sweep(y_true, y_prob, **costs)
    return float(sweep.loc[sweep["cost"].idxmin(), "threshold"])
