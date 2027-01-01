"""What a pricing actuary needs to implement a tariff: rating factor tables, one-way A/E,
dislocation, off-balance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import settings as cfg
from src.features import add_glm_columns

TELEMATICS_BANDS = {
    # rating variable: (column in portfolio units, km-based bands shown to the user, to portfolio
    # units)
    "harsh brakes per 1,000 km": ("log_brake_08miles", [0, 1, 2, 4, 8, 16, 32], cfg.MILES_TO_KM),
    "harsh accelerations per 1,000 km": (
        "log_accel_08miles",
        [0, 1, 2, 4, 8, 16, 32],
        cfg.MILES_TO_KM,
    ),
    "km driven per year": (
        "log_total_miles_driven",
        [1000, 2500, 5000, 10000, 20000, 30000],
        1 / cfg.MILES_TO_KM,
    ),
}
SHARE_FACTORS = {
    "share of days driven": "annual_pct_driven",
    "share of km in morning rush": "pct_drive_rush_am",
    "share of km in evening rush": "pct_drive_rush_pm",
    "share of km at the weekend": "pct_drive_wkend",
}


def rating_factor_table(glm_res, portfolio: pd.DataFrame) -> pd.DataFrame:
    """The tariff as a pricing actuary files it: one row per factor level, with a 95 % CI and
    exposure share.

    Categorical factors are relative to their largest level. Continuous factors are tabulated at
    bands and shown relative to the portfolio median, so the table can be loaded into a rating
    engine as lookup tables.
    """
    params, ci, cov = glm_res.params, glm_res.conf_int(), glm_res.cov_params()
    data = add_glm_columns(portfolio)
    e = data.exposure
    rows = []
    for var in ("marital", "car_use", "region", "age_band"):
        levels = data[var].astype(str)
        share = e.groupby(levels).sum() / e.sum()
        term = {
            lv: (f"C({var})[T.{lv}]" if var != "age_band" else f"age_band[T.{lv}]")
            for lv in share.index
        }
        if not any(t in params for t in term.values()):
            continue
        base = share.idxmax()  # actuarial convention: the level with the most exposure is the base
        b = lambda lv: params.get(term[lv], 0.0)  # noqa: E731  (model reference level has coefficient 0)
        for lv in share.index:
            d = b(lv) - b(base)
            ti, tb = term[lv], term[base]
            var_d = (
                (cov.loc[ti, ti] if ti in params else 0)
                + (cov.loc[tb, tb] if tb in params else 0)
                - 2 * (cov.loc[ti, tb] if ti in params and tb in params else 0)
            )
            se = np.sqrt(max(var_d, 0))
            rows.append(
                {
                    "factor": var,
                    "level": f"{lv} (base)" if lv == base else lv,
                    "relativity": np.exp(d),
                    "ci_low": np.exp(d - 1.96 * se),
                    "ci_high": np.exp(d + 1.96 * se),
                    "exposure_share": share[lv],
                }
            )
    for name, term in [
        ("car age (per year)", "car_age"),
        ("years without claims (per year)", "years_noclaims"),
    ]:
        rows.append(
            {
                "factor": name,
                "level": "per unit",
                "relativity": np.exp(params[term]),
                "ci_low": np.exp(ci.loc[term, 0]),
                "ci_high": np.exp(ci.loc[term, 1]),
                "exposure_share": 1.0,
            }
        )
    for name, (term, bands, to_units) in TELEMATICS_BANDS.items():
        raw = data[term.replace("log_", "")] / to_units  # back to km-based units
        ref = float(raw.median())
        b, (cl, ch) = params[term], ci.loc[term]
        for v in bands:
            ratio = (1 + v * to_units) / (1 + ref * to_units)
            rows.append(
                {
                    "factor": name,
                    "level": f"{v:,}",
                    "relativity": ratio**b,
                    "ci_low": min(ratio**cl, ratio**ch),
                    "ci_high": max(ratio**cl, ratio**ch),
                    "exposure_share": np.nan,
                    "note": f"relative to portfolio median {ref:,.1f}",
                }
            )
    for name, term in SHARE_FACTORS.items():
        ref = float(data[term].median())
        for v in (
            (0.0, 0.25, 0.5, 0.75, 1.0)
            if term == "annual_pct_driven"
            else (0.0, 0.1, 0.2, 0.3, 0.5)
        ):
            d = v - ref
            rows.append(
                {
                    "factor": name,
                    "level": f"{v:.0%}",
                    "relativity": np.exp(params[term] * d),
                    "ci_low": np.exp(min(ci.loc[term, 0] * d, ci.loc[term, 1] * d)),
                    "ci_high": np.exp(max(ci.loc[term, 0] * d, ci.loc[term, 1] * d)),
                    "exposure_share": np.nan,
                    "note": f"relative to portfolio median {ref:.0%}",
                }
            )
    return pd.DataFrame(rows)


def one_way(
    df: pd.DataFrame, by, observed: str, expected: str, exposure: str = "exposure"
) -> pd.DataFrame:
    """Actual vs expected claims per level of one factor (the first check of any tariff)."""
    t = df.groupby(by, observed=True).agg(
        exposure=(exposure, "sum"), observed=(observed, "sum"), expected=(expected, "sum")
    )
    t["exposure_share"] = t.exposure / t.exposure.sum()
    t["observed_freq"], t["expected_freq"] = t.observed / t.exposure, t.expected / t.exposure
    t["actual_over_expected"] = t.observed / t.expected
    return t


def off_balance(old_premium, new_premium) -> float:
    """Factor that makes the new tariff collect the same total premium as the current one."""
    return float(np.sum(old_premium) / np.sum(new_premium))


def dislocation(
    old_premium,
    new_premium,
    cap: float = cfg.DISLOCATION_CAP,
    buckets=(-1, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, np.inf),
) -> dict:
    """How many customers see their premium go up or down, and by how much, when the tariff
    changes.

    The new tariff is first rebalanced to the same total premium (off-balance). With a cap, each
    change is limited to ±cap and the rebalancing factor is solved again so the capped move is
    still revenue-neutral.
    """
    from scipy.optimize import brentq

    old = np.asarray(old_premium, float)
    new = np.asarray(new_premium, float)
    ob = off_balance(old, new)
    change = new * ob / old - 1
    # With a cap, find the rebalancing factor k such that the capped premiums collect the same
    # total:
    # sum(old * (1 + clip(new * k / old - 1, -cap, cap))) = sum(old). The cap then holds exactly.
    capped_total = lambda k: np.sum(old * (1 + np.clip(new * k / old - 1, -cap, cap))) - old.sum()  # noqa: E731
    ob_cap = brentq(capped_total, ob / 100, ob * 100)
    change_capped = np.clip(new * ob_cap / old - 1, -cap, cap)
    labels = [
        "< -50 %",
        "-50 to -25 %",
        "-25 to -10 %",
        "-10 to +10 %",
        "+10 to +25 %",
        "+25 to +50 %",
        "> +50 %",
    ]
    edge = 1 - 1e-9  # a change of exactly ±cap belongs to the bucket that ends at the cap
    table = pd.DataFrame(
        {
            "uncapped": pd.Series(pd.cut(change * edge, buckets, labels=labels))
            .value_counts(normalize=True)
            .reindex(labels),
            "capped": pd.Series(pd.cut(change_capped * edge, buckets, labels=labels))
            .value_counts(normalize=True)
            .reindex(labels),
        }
    )
    return {
        "off_balance": ob,
        "off_balance_after_cap": ob_cap,
        "change": change,
        "change_capped": change_capped,
        "table": table,
        "share_up": float((change > 0.1).mean()),
        "share_down": float((change < -0.1).mean()),
        "share_capped": float((np.abs(new * ob_cap / old - 1) > cap).mean()),
    }
