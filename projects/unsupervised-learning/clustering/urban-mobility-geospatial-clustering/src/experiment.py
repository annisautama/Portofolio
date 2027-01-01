"""Designing the pilot for the where-to-wait rule: interference at scale and a switchback experiment (simulation).

The offline test in notebook 10 moves one driver while every other driver stays. A real rule is followed by many
drivers at once, and drivers who move compete for the same requests. This module makes that competition explicit
with a deliberately simple supply model, then uses it to choose an experiment design.

Supply model (assumptions, stated and tested, not estimated):
- the drivers freed in a zone-hour are the drop-offs there;
- a freed driver waits in one zone for that hour and serves at most one request there;
- the requests of a zone-hour are shared equally among the drivers waiting in it.

Utilisation = share of freed drivers who get a request within the hour. The model ignores drivers carried over from
earlier hours, cruising, cancellations and prices, so it is used to compare designs and to size a pilot, not to
promise an effect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COMPLIANCE = 0.5   # assumed share of drivers who follow a suggestion in the pilot


def build_market(df: pd.DataFrame, rec: pd.DataFrame) -> pd.DataFrame:
    """One row per zone-hour: realised requests and drop-offs, forecasts, the rule's target and its row index."""
    cols = ["zone", "ts", "y", "dropoffs", "lightgbm", "dropoffs_4w"]
    mk = df[cols].merge(rec, on=["zone", "ts"]).sort_values(["ts", "zone"]).reset_index(drop=True)
    pos = pd.Series(np.arange(len(mk)), index=pd.MultiIndex.from_frame(mk[["zone", "ts"]]))
    mk["tgt"] = pos.reindex(pd.MultiIndex.from_arrays([mk["target"], mk["ts"]])).to_numpy()
    if mk["tgt"].isna().any():
        raise ValueError("every target zone-hour must be in the market")
    mk["tgt"] = mk["tgt"].astype(int)
    mk["moves"] = mk["target"] != mk["zone"]
    return mk


def naive_shares(mk: pd.DataFrame) -> np.ndarray:
    """The rule as a driver sees it: every driver freed where the rule says 'move' moves."""
    return mk["moves"].to_numpy(float)


def capacity_shares(mk: pd.DataFrame) -> np.ndarray:
    """Share of freed drivers to move, from forecasts only, so that no target receives more than its expected gap.

    Expected surplus at the origin = expected drop-offs - forecast requests; expected gap at the target = forecast
    requests - expected drop-offs. Origins offer their surplus; each target scales the offers down to its gap."""
    f, e = mk["lightgbm"].to_numpy(float), mk["dropoffs_4w"].to_numpy(float)
    tgt, moves = mk["tgt"].to_numpy(), mk["moves"].to_numpy()
    surplus, gap = np.maximum(0.0, e - f), np.maximum(0.0, f - e)
    offer = np.where(moves & (e > 0), np.minimum(1.0, surplus / np.maximum(e, 1e-9)), 0.0)
    planned = np.bincount(tgt, weights=offer * e, minlength=len(mk))
    scale = np.where(planned > 0, np.minimum(1.0, gap / np.maximum(planned, 1e-9)), 0.0)
    return offer * scale[tgt]


def waiting_supply(mk: pd.DataFrame, share: np.ndarray) -> np.ndarray:
    """Drivers waiting in each zone-hour when ``share`` of each origin's freed drivers move to its target."""
    d = mk["dropoffs"].to_numpy(float)
    moved = share * d * mk["moves"].to_numpy()
    return d - moved + np.bincount(mk["tgt"].to_numpy(), weights=moved, minlength=len(mk))


def win_rate(mk: pd.DataFrame, supply: np.ndarray) -> np.ndarray:
    """Probability that a driver waiting in the zone-hour gets a request."""
    r = mk["y"].to_numpy(float)
    return np.where(supply > 0, np.minimum(1.0, r / np.maximum(supply, 1e-9)), 0.0)


def requests_won(mk: pd.DataFrame, share: np.ndarray, followers: np.ndarray | None = None) -> np.ndarray:
    """Expected requests won by the drivers freed in each origin row.

    ``share`` sets where drivers wait (and so the competition everywhere); ``followers`` is the share of the
    origin's drivers whose outcome is read as movers (default: the same as ``share``)."""
    followers = share if followers is None else followers
    q = win_rate(mk, waiting_supply(mk, share))
    moves = mk["moves"].to_numpy()
    mv = followers * moves
    return (mv * q[mk["tgt"].to_numpy()] + (1 - mv) * q) * mk["dropoffs"].to_numpy(float)


def utilisation(mk: pd.DataFrame, share: np.ndarray) -> float:
    return float(requests_won(mk, share).sum() / mk["dropoffs"].sum())


def driver_ab(mk: pd.DataFrame, rule_share: np.ndarray, treated: float = 0.5) -> tuple[float, float]:
    """A driver-level A/B test: ``treated`` of all drivers follow the rule, the rest never do.

    Returns utilisation of treated and of control drivers. Both groups share the same zones, so the difference is
    not the effect of rolling the rule out to everyone (interference)."""
    q = win_rate(mk, waiting_supply(mk, treated * rule_share))
    d, moves, tgt = mk["dropoffs"].to_numpy(float), mk["moves"].to_numpy(), mk["tgt"].to_numpy()
    a = rule_share * moves
    u_t = ((a * q[tgt] + (1 - a) * q) * d).sum() / d.sum()
    u_c = (q * d).sum() / d.sum()
    return float(u_t), float(u_c)


def _two_way_demean(values: list[np.ndarray], g1: np.ndarray, g2: np.ndarray, w: np.ndarray, iters: int = 20):
    """Remove weighted means of two crossed groupings (alternating projections), in place."""
    for _ in range(iters):
        for g in (g1, g2):
            tot = np.maximum(np.bincount(g, weights=w), 1e-12)
            for v in values:
                v -= (np.bincount(g, weights=v * w) / tot)[g]


def switchback(mk: pd.DataFrame, region: np.ndarray, rule_share: np.ndarray, block_hours: int = 2,
               compliance: float = COMPLIANCE, days: int | None = None, n_sim: int = 200, seed: int = 0) -> np.ndarray:
    """Estimates of the rule's effect on utilisation from ``n_sim`` random switchback assignments.

    Unit = region x time block, treated with probability 1/2. In a treated unit ``compliance`` of the drivers freed
    there follow the rule; drivers who move may wait in a neighbouring region (spill-over). Outcome = utilisation of
    the drivers freed in the unit. Estimator: weighted regression on treatment with region and time-block fixed
    effects."""
    hours = ((mk["ts"] - mk["ts"].min()) / pd.Timedelta("1h")).astype(int).to_numpy()
    block = hours // block_hours
    keep = np.ones(len(mk), bool) if days is None else hours < days * 24
    unit = pd.factorize(pd.MultiIndex.from_arrays([region, block]))[0]
    n_units = unit.max() + 1
    d = mk["dropoffs"].to_numpy(float)
    d_unit = np.bincount(unit[keep], weights=d[keep], minlength=n_units)
    u_region = np.zeros(n_units, int)
    u_block = np.zeros(n_units, int)
    u_region[unit], u_block[unit] = region, block
    ok = d_unit > 0
    g1, g2 = pd.factorize(u_region[ok])[0], pd.factorize(u_block[ok])[0]
    rng = np.random.default_rng(seed)
    out = np.empty(n_sim)
    for i in range(n_sim):
        treat = rng.random(n_units) < 0.5
        won = requests_won(mk, compliance * rule_share * treat[unit])
        y = np.bincount(unit[keep], weights=won[keep], minlength=n_units)[ok] / d_unit[ok]
        t = treat[ok].astype(float)
        w = d_unit[ok]
        _two_way_demean([y, t], g1, g2, w)
        out[i] = (w * t * y).sum() / (w * t * t).sum()
    return out


def mde(se: float, alpha_z: float = 1.96, power_z: float = 0.84) -> float:
    """Minimum detectable effect for a two-sided 5 % test with 80 % power."""
    return (alpha_z + power_z) * se
