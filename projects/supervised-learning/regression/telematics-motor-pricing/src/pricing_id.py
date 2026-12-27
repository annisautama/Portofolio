"""Indonesia business case: pricing inside the OJK tariff band, cross-subsidy, adverse selection,
coaching."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import settings as cfg


def risk_percentile(score) -> np.ndarray:
    """0 = safest policy, 1 = riskiest, by predicted pure premium."""
    s = pd.Series(np.asarray(score, float))
    return ((s.rank(method="average") - 0.5) / len(s)).to_numpy()


def band_rate(percentile, band=cfg.OJK_BAND) -> np.ndarray:
    """Place each policy inside the regulator's band: safest at the lower bound, riskiest at the
    upper bound."""
    lo, hi = band
    return lo + (hi - lo) * np.asarray(percentile)


def scale_losses(
    actual_loss,
    exposure,
    band=cfg.OJK_BAND,
    target_lr=cfg.MARKET_CLAIMS_RATIO,
    sum_insured=cfg.EXAMPLE_SUM_INSURED_IDR,
) -> np.ndarray:
    """Express losses in Rupiah so that a flat mid-band tariff gives the market claims ratio (≈ 40
    %).

    The source portfolio is Canadian and synthetic: only its *relative* risk differences are used,
    never its currency amounts.
    """
    flat_premium = np.mean(band) * sum_insured * np.asarray(exposure)
    return np.asarray(actual_loss) * target_lr * flat_premium.sum() / np.sum(actual_loss)


def cross_subsidy(
    pred_pp,
    actual_loss,
    exposure,
    q: int = 5,
    band=cfg.OJK_BAND,
    sum_insured=cfg.EXAMPLE_SUM_INSURED_IDR,
) -> pd.DataFrame:
    """With one flat tariff, who pays for whom? Loss ratio per quintile of predicted risk."""
    loss = scale_losses(actual_loss, exposure, band, sum_insured=sum_insured)
    prem = np.mean(band) * sum_insured * np.asarray(exposure)
    df = pd.DataFrame(
        {
            "quintile": pd.qcut(
                pd.Series(pred_pp).rank(method="first"), q, labels=range(1, q + 1)
            ),
            "premium": prem,
            "loss": loss,
            "exposure": exposure,
        }
    )
    t = df.groupby("quintile", observed=True).agg(
        policies=("loss", "size"),
        premium=("premium", "sum"),
        claims=("loss", "sum"),
        exposure=("exposure", "sum"),
    )
    t["loss_ratio"] = t["claims"] / t["premium"]
    t["premium_per_policy_year"] = t["premium"] / t["exposure"]
    t["claims_per_policy_year"] = t["claims"] / t["exposure"]
    return t


def within_band(
    pred_pp,
    actual_loss,
    exposure,
    q: int = 5,
    band=cfg.OJK_BAND,
    sum_insured=cfg.EXAMPLE_SUM_INSURED_IDR,
) -> pd.DataFrame:
    """Same portfolio, priced by risk inside the band. How much of the cross-subsidy can the band
    remove?"""
    loss = scale_losses(actual_loss, exposure, band, sum_insured=sum_insured)
    rate = band_rate(risk_percentile(pred_pp), band)
    df = pd.DataFrame(
        {
            "quintile": pd.qcut(
                pd.Series(pred_pp).rank(method="first"), q, labels=range(1, q + 1)
            ),
            "flat": np.mean(band) * sum_insured * np.asarray(exposure),
            "banded": rate * sum_insured * np.asarray(exposure),
            "loss": loss,
        }
    )
    t = df.groupby("quintile", observed=True)[["flat", "banded", "loss"]].sum()
    t["lr_flat"], t["lr_banded"] = t["loss"] / t["flat"], t["loss"] / t["banded"]
    t["premium_change"] = t["banded"] / t["flat"] - 1
    return t


def adverse_selection(
    pred_pp,
    actual_loss,
    exposure,
    switch_rates=(0.1, 0.25, 0.5),
    band=cfg.OJK_BAND,
    sum_insured=cfg.EXAMPLE_SUM_INSURED_IDR,
    seed: int = 0,
) -> pd.DataFrame:
    """Two insurers. The incumbent charges everyone mid-band. A telematics insurer prices inside
    the band.

    Customers who would pay less at the telematics insurer move with probability `s`; nobody moves
    to pay more. Returns each insurer's loss ratio after the move.
    """
    rng = np.random.default_rng(seed)
    loss = scale_losses(actual_loss, exposure, band, sum_insured=sum_insured)
    e = np.asarray(exposure)
    flat = np.mean(band) * sum_insured * e
    banded = band_rate(risk_percentile(pred_pp), band) * sum_insured * e
    cheaper = banded < flat
    rows = []
    for s in switch_rates:
        moved = cheaper & (rng.random(len(e)) < s)
        rows.append(
            {
                "switch_rate": s,
                "policies_moved": int(moved.sum()),
                "telematics_lr": loss[moved].sum() / banded[moved].sum(),
                "incumbent_lr_before": loss.sum() / flat.sum(),
                "incumbent_lr_after": loss[~moved].sum() / flat[~moved].sum(),
            }
        )
    return pd.DataFrame(rows)


def rupiah_impact(
    claims_reduction: float,
    premium_idr: float = 1e12,
    claims_ratio: float = cfg.MARKET_CLAIMS_RATIO,
) -> float:
    """Claims saved (Rp) for an insurer with `premium_idr` motor premium, for a relative reduction
    in claims."""
    return premium_idr * claims_ratio * claims_reduction
