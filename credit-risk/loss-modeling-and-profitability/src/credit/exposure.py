"""Exposure at default for a revolving line: the credit conversion factor (CCF)."""

import numpy as np
import pandas as pd

from . import config


def realised_ccf(limit, balance_before, balance_near_default, min_undrawn_share=config.CCF_MIN_UNDRAWN_SHARE):
    """Share of the undrawn limit drawn before default. NaN where too little was undrawn to measure it."""
    limit, b0, b1 = (np.asarray(a, float) for a in (limit, balance_before, balance_near_default))
    undrawn = limit - b0
    ok = undrawn > min_undrawn_share * limit
    out = np.full(len(limit), np.nan)
    out[ok] = np.clip((b1[ok] - b0[ok]) / undrawn[ok], 0, 1)
    return out


def fit_ccf(util_before, ccf, bins=config.CCF_UTIL_BINS) -> pd.DataFrame:
    """Mean CCF by utilisation band at the reference date."""
    d = pd.DataFrame({"util": np.clip(util_before, 0, 1), "ccf": ccf}).dropna()
    d["band"] = pd.cut(d.util, bins, include_lowest=True)
    t = d.groupby("band", observed=False).ccf.agg(["mean", "size"]).rename(columns={"mean": "ccf", "size": "accounts"})
    t["ccf"] = t.ccf.fillna(d.ccf.mean())
    return t


def ead(table: pd.DataFrame, limit, balance, bins=config.CCF_UTIL_BINS) -> np.ndarray:
    """EAD = balance + CCF(utilisation band) x undrawn limit."""
    limit, balance = np.asarray(limit, float), np.asarray(balance, float)
    util = np.clip(balance / limit, 0, 1)
    idx = np.clip(np.searchsorted(bins, util, side="left") - 1, 0, len(table) - 1)
    return balance + table.ccf.to_numpy()[idx] * np.clip(limit - balance, 0, None)
