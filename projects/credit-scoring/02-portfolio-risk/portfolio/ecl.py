"""Expected credit loss under PSAK 109 (the Indonesian standard aligned with IFRS 9).

Stage 1: 12-month ECL. Stage 2 (significant increase in credit risk) and stage 3 (credit-impaired): lifetime ECL.
ECL = sum over future months of PD(default in that month) x EAD(balance then) x LGD, discounted at the loan rate.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import book, config


@dataclass
class Parameters:
    hazard: pd.DataFrame  # monthly default hazard by months on book (rows) and grade (columns)
    pd_delinquent: dict  # stage -> probability that a delinquent loan ends in charge-off
    lgd: pd.Series  # by grade


def calibrate(history: pd.DataFrame, calibration_date: str = config.CALIBRATION_DATE) -> Parameters:
    """Hazards and LGD from the history loans; delinquent PDs from their book on the calibration date."""
    from .vintage import hazards

    snap = book.snapshot(history, calibration_date)
    pd_del = {s: float(snap[snap.stage == s]["default"].mean()) for s in (2, 3)}
    return Parameters(hazards(history), pd_del, book.lgd_by_grade(history))


def _performing(snap: pd.DataFrame, horizon: int, p: Parameters, pd_mult=1.0, lgd_add=0.0):
    """ECL and PD over `horizon` months for loans still paying, all loans at once (loans x months)."""
    grades = list(p.hazard.columns)
    hz_table = p.hazard.to_numpy().T  # grade x month on book
    g = snap.grade.map({k: i for i, k in enumerate(grades)}).to_numpy()
    mob = snap.mob.to_numpy()[:, None]
    t = np.arange(1, horizon + 1)[None, :]
    month = mob + t  # month on book of each future month
    alive = month <= config.TERM
    hz = np.where(alive, hz_table[g[:, None], np.clip(month, 1, config.TERM) - 1], 0.0)
    hz = np.clip(hz * pd_mult, 0, 1)
    survive = np.cumprod(np.concatenate([np.ones((len(g), 1)), 1 - hz[:, :-1]], axis=1), axis=1)
    marginal = survive * hz
    rate = snap.borrower_rate.to_numpy()[:, None]
    ead = book.scheduled_balance(
        snap.amount_borrowed.to_numpy()[:, None], rate, snap.installment.to_numpy()[:, None], month - 1
    )
    disc = (1 + rate / 12) ** -t
    lgd = np.minimum(p.lgd.reindex(snap.grade).to_numpy() + lgd_add, 1.0)
    return (marginal * ead * disc).sum(axis=1) * lgd, marginal.sum(axis=1)


def allowance(snap: pd.DataFrame, p: Parameters, pd_mult: float = 1.0, lgd_add: float = 0.0) -> pd.DataFrame:
    """ECL per loan on the reporting date, with the 12-month and lifetime amounts and the PD used."""
    e12, pd12 = _performing(snap, 12, p, pd_mult, lgd_add)
    elt, pdlt = _performing(snap, config.TERM, p, pd_mult, lgd_add)
    stage = snap.stage.to_numpy()
    pd_del = np.minimum(np.array([0.0, 0.0, p.pd_delinquent[2], p.pd_delinquent[3]])[stage] * pd_mult, 1.0)
    lgd = np.minimum(p.lgd.reindex(snap.grade).to_numpy() + lgd_add, 1.0)
    e_del = pd_del * snap.balance.to_numpy() * lgd
    late = stage > 1
    e = pd.DataFrame(
        {
            "ecl_12m": np.where(late, e_del, e12),
            "ecl_lifetime": np.where(late, e_del, elt),
            "pd_12m": np.where(late, pd_del, pd12),
            "pd_lifetime": np.where(late, pd_del, pdlt),
        },
        index=snap.index,
    )
    e["ecl"] = np.where(stage == 1, e.ecl_12m, e.ecl_lifetime)
    return e


def weighted(snap: pd.DataFrame, p: Parameters, scenarios=config.SCENARIOS) -> dict:
    """Probability-weighted ECL over forward-looking scenarios (PD multipliers)."""
    out = {}
    for name, (w, mult) in scenarios.items():
        out[name] = {"weight": w, "pd_multiplier": mult, "ecl": float(allowance(snap, p, pd_mult=mult).ecl.sum())}
    out["weighted"] = float(sum(v["weight"] * v["ecl"] for v in out.values() if isinstance(v, dict)))
    return out


def by_stage(snap: pd.DataFrame, e: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({"loans": snap.groupby("stage").size(), "balance": snap.groupby("stage").balance.sum()})
    t["ecl"] = e.groupby(snap.stage).ecl.sum()
    t["coverage"] = t.ecl / t.balance
    t["share_of_balance"] = t.balance / t.balance.sum()
    return t


def backtest(snap: pd.DataFrame, e: pd.DataFrame, booked: float | None = None) -> dict:
    """ECL against the loss that happened afterwards (the loans have all run to the end).

    `booked` is the allowance actually held: under PSAK 109 the probability-weighted ECL over the forward-looking
    scenarios. Without it, the allowance of the single scenario `e` is used.
    """
    horizon12 = snap.default_mob <= snap.mob + 12
    realised_12m = float(snap.net_loss[(snap["default"] == 1) & ((snap.stage > 1) | horizon12)].sum())
    return {
        "ecl_allowance": float(e.ecl.sum()) if booked is None else float(booked),
        "ecl_base_scenario": float(e.ecl.sum()),
        "ecl_lifetime_all": float(e.ecl_lifetime.sum()),
        "realised_loss_12m_stage1_plus_delinquent": realised_12m,
        "realised_loss_lifetime": float(snap.net_loss.sum()),
    }
