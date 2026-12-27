"""A transparent tariff card: the telematics GLM exported to JSON and evaluated without
statsmodels."""

from __future__ import annotations

import json
import math

import numpy as np

from src import settings as cfg
from src.features import AGE_BINS, AGE_LABELS


def export_card(glm_res, reference_rates, path=cfg.TARIFF_CARD_PATH, extra=None) -> dict:
    card = {
        "params": {k: float(v) for k, v in glm_res.params.items()},
        "portfolio_rate_quantiles": [
            float(x) for x in np.quantile(reference_rates, np.linspace(0, 1, 101))
        ],
        "portfolio_mean_rate": float(np.mean(reference_rates)),
        **(extra or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(card, indent=2))
    return card


def reference_policy(df) -> dict:
    """The portfolio's typical policy (modes and medians): the base against which a quote is
    explained."""
    cats = {c: str(df[c].mode()[0]) for c in ("marital", "car_use", "region")}
    nums = {
        c: float(df[c].median())
        for c in (
            "insured_age",
            "car_age",
            "annual_miles_drive",
            "years_noclaims",
            "total_miles_driven",
            "annual_pct_driven",
            "pct_drive_rush_am",
            "pct_drive_rush_pm",
            "pct_drive_wkend",
            "brake_08miles",
            "accel_08miles",
            "credit_score",
        )
    }
    return cats | nums


def load_card(path=cfg.TARIFF_CARD_PATH) -> dict:
    return json.loads(path.read_text())


def _age_band(age: float) -> str:
    for lo, hi, lab in zip(AGE_BINS[:-1], AGE_BINS[1:], AGE_LABELS):
        if lo < age <= hi:
            return lab
    return AGE_LABELS[-1]


def contributions(card: dict, policy: dict) -> dict:
    """Linear-predictor term per rating factor (log scale). exp(sum) = claims per policy-year."""
    p = card["params"]
    out = {"base": p["Intercept"]}
    for var in ("insured_sex", "marital", "car_use", "region"):
        if var in policy:
            out[var] = p.get(f"C({var})[T.{policy[var]}]", 0.0)
    out["age_band"] = p.get(f"age_band[T.{_age_band(policy['insured_age'])}]", 0.0)
    numeric = {
        "car_age": policy["car_age"],
        "credit_score": policy.get("credit_score", 0),
        "log_annual_miles_drive": math.log1p(policy["annual_miles_drive"]),
        "years_noclaims": policy["years_noclaims"],
        "log_total_miles_driven": math.log1p(policy.get("total_miles_driven", 0)),
        "annual_pct_driven": policy.get("annual_pct_driven", 0),
        "pct_drive_rush_am": policy.get("pct_drive_rush_am", 0),
        "pct_drive_rush_pm": policy.get("pct_drive_rush_pm", 0),
        "pct_drive_wkend": policy.get("pct_drive_wkend", 0),
        "log_brake_08miles": math.log1p(policy.get("brake_08miles", 0)),
        "log_accel_08miles": math.log1p(policy.get("accel_08miles", 0)),
    }
    for k, v in numeric.items():
        if k in p:
            out[k] = p[k] * v
    return out


def relative_contributions(card: dict, policy: dict) -> dict:
    """Each rating factor as a multiplier against the portfolio's typical policy (1.0 = same as
    typical)."""
    ref = card.get("reference_policy")
    c = contributions(card, policy)
    r = contributions(card, ref) if ref else {k: 0.0 for k in c}
    return {k: math.exp(v - r.get(k, 0.0)) for k, v in c.items() if k != "base"}


def rate(card: dict, policy: dict) -> float:
    return float(math.exp(sum(contributions(card, policy).values())))


def percentile(card: dict, r: float) -> float:
    q = np.asarray(card["portfolio_rate_quantiles"])
    return float(np.interp(r, q, np.linspace(0, 1, len(q))))
