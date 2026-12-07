"""Multiclass + ordinal + trip-level metrics, and the shared plot style."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    balanced_accuracy_score, f1_score, log_loss, mean_absolute_error, roc_auc_score,
)

from src import config

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Sequential single-hue ramp for the ordered risk classes (Low -> Very High).
RISK_COLORS = ["#b9d5f5", "#6aa6ea", "#257de0", "#123f73"]
PALETTE = {"primary": SERIES[0], "accent": SERIES[1], "muted": "#b5b5b5", "text": "#191919", "text2": "#666666"}


def expected_risk(proba) -> np.ndarray:
    return np.asarray(proba) @ np.arange(np.asarray(proba).shape[1])


def multiclass_metrics(y_true, proba) -> dict:
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    proba = proba / proba.sum(1, keepdims=True)
    y_pred = proba.argmax(1)
    elevated = (y_true >= 2).astype(int)
    elevated_score = proba[:, 2:].sum(1)
    out = {
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=range(4), zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "ordinal_mae": mean_absolute_error(y_true, expected_risk(proba)),
        "log_loss": log_loss(y_true, np.clip(proba, 1e-7, 1), labels=range(4)),
        "elevated_risk_auc": roc_auc_score(elevated, elevated_score) if 0 < elevated.sum() < len(elevated) else np.nan,
    }
    present = np.unique(y_true)
    if len(present) == 4:
        out["multiclass_roc_auc_ovr"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
    return {k: float(v) for k, v in out.items()}


def trip_scores(trip_ids, proba, y_true=None) -> pd.DataFrame:
    """UBI trip score: expected risk level scaled to 0-100, plus share of time at elevated risk."""
    df = pd.DataFrame({"trip_id": np.asarray(trip_ids), "exp": expected_risk(proba),
                       "elev": np.asarray(proba)[:, 2:].sum(1)})
    if y_true is not None:
        y = np.asarray(y_true)
        df["true_exp"], df["true_elev"] = y, (y >= 2).astype(float)
    agg = df.groupby("trip_id").mean()
    out = pd.DataFrame({"risk_score": 100 * agg["exp"] / 3, "elevated_share": agg["elev"]})
    if y_true is not None:
        out["label_risk_score"] = 100 * agg["true_exp"] / 3
        out["label_elevated_share"] = agg["true_elev"]
    return out.sort_values("risk_score", ascending=False)


def rank_agreement(scores: pd.DataFrame) -> float:
    return float(spearmanr(scores["risk_score"], scores["label_risk_score"]).statistic)


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 12,
        "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919",
        "xtick.color": "#666666", "ytick.color": "#666666", "axes.prop_cycle": plt.cycler(color=SERIES),
    })
