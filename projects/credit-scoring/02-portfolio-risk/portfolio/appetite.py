"""Risk appetite: each metric against its early-warning trigger (amber) and limit (red)."""

import pandas as pd

from . import config


def status(value: float, trigger: float, limit: float, higher_is_worse: bool) -> str:
    worse = (lambda a, b: a >= b) if higher_is_worse else (lambda a, b: a <= b)
    if worse(value, limit):
        return "Red: limit breached"
    if worse(value, trigger):
        return "Amber: above trigger" if higher_is_worse else "Amber: below trigger"
    return "Green: within appetite"


def dashboard(metrics: dict, appetite=config.APPETITE) -> pd.DataFrame:
    rows = []
    for key, a in appetite.items():
        v = metrics[key]
        rows.append(
            {
                "metric": a["label"],
                "value": v,
                "trigger": a["trigger"],
                "limit": a["limit"],
                "status": status(v, a["trigger"], a["limit"], a["higher_is_worse"]),
            }
        )
    return pd.DataFrame(rows)
