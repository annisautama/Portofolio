"""Turn calibrated class probabilities into decisions: cost-aware labels and UBI tiers."""
from __future__ import annotations

import numpy as np

from src import config

TIER_BANDS = [(0, 15, "Preferred"), (15, 30, "Standard"), (30, 45, "Watch"), (45, 101, "Intervention")]


def cost_sensitive_labels(proba, cost_matrix=None) -> np.ndarray:
    """Bayes decision: pick the class with the lowest expected cost, not the highest probability."""
    C = np.asarray(cost_matrix if cost_matrix is not None else config.COST_MATRIX, dtype=float)
    return (np.asarray(proba) @ C).argmin(1)


def average_cost(y_true, y_pred, cost_matrix=None) -> float:
    C = np.asarray(cost_matrix if cost_matrix is not None else config.COST_MATRIX, dtype=float)
    return float(C[np.asarray(y_true), np.asarray(y_pred)].mean())


def underestimation_rate(y_true, y_pred) -> float:
    """Share of elevated-risk seconds (High / Very High) that were labelled lower than they are."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    m = y_true >= 2
    return float((y_pred[m] < y_true[m]).mean()) if m.any() else float("nan")


def ubi_tier(score: float) -> str:
    for lo, hi, name in TIER_BANDS:
        if lo <= score < hi:
            return name
    return TIER_BANDS[-1][2]
