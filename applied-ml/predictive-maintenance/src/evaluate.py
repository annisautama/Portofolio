"""Metric computation and standard evaluation plots."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, precision_score,
    recall_score, roc_auc_score,
)

# Validated categorical order (CVD-safe for adjacent pairs; first 3 safe for scatter).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PALETTE = {"primary": SERIES[0], "failure": SERIES[1], "third": SERIES[2],
           "muted": "#b5b5b5", "text": "#191919", "text2": "#666666"}


def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def set_style():
    plt.rcParams.update(
        {
            "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
            "axes.spines.top": False, "axes.spines.right": False,
            "axes.grid": True, "grid.alpha": 0.25, "font.size": 10,
            "axes.titleweight": "bold", "axes.titlesize": 12,
            "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919",
            "xtick.color": "#666666", "ytick.color": "#666666",
            "axes.prop_cycle": plt.cycler(color=SERIES),
        }
    )
