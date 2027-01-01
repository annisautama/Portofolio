"""Vintage curves and default hazards by months on book."""

import numpy as np
import pandas as pd

from . import config


def curves(d: pd.DataFrame, by: str = "vintage", value: str = "count") -> pd.DataFrame:
    """Cumulative default (count) or cumulative net loss (share of amount lent) by months on book, per cohort."""
    mobs = np.arange(1, config.TERM + config.CHARGE_OFF_LAG_MONTHS + 1)
    out = {}
    for key, g in d.groupby(by):
        dm = g.default_mob.to_numpy()
        if value == "count":
            out[key] = [np.nansum(dm <= m) / len(g) for m in mobs]
        else:
            loss = g.net_loss.to_numpy()
            out[key] = [loss[dm <= m].sum() / g.amount_borrowed.sum() for m in mobs]
    return pd.DataFrame(out, index=pd.Index(mobs, name="months_on_book"))


def hazards(d: pd.DataFrame, by: str = "grade") -> pd.DataFrame:
    """Monthly default hazard: loans defaulting at month m / loans still paying at the start of month m."""
    mobs = np.arange(1, config.TERM + 1)
    out = {}
    for key, g in d.groupby(by):
        exit_mob, dm = g.exit_mob.to_numpy(), g.default_mob.to_numpy()
        at_risk = np.array([(exit_mob >= m).sum() for m in mobs])
        events = np.array([(dm == m).sum() for m in mobs])
        out[key] = np.where(at_risk > 0, events / np.maximum(at_risk, 1), 0.0)
    return pd.DataFrame(out, index=pd.Index(mobs, name="months_on_book"))
