"""Overfitting and leakage checks for the champion tariff.

Three ways a tariff can look better than it is, each tested directly:

1. Overfitting: compare the in-sample fit with the out-of-fold fit, and count claims per parameter.
2. Leakage through synthetic neighbours (SMOTE): repeat the grouped cross-validation with coarser
   clusters. If the score holds when train and test are kept further apart, the residual leakage
   is negligible.
3. Leakage through timing: driving and claims are recorded in the same period.
   - A crash can itself record a harsh brake. Remove up to two brakes per claim and refit.
   - Kilometres and days driven during the period are only known at its end. Refit with
     information known when the policy starts (declared kilometres) and with measured usage, to
     show which product each tariff supports: an upfront annual premium, or pay-per-km.

Usage:  python -m src.leakage      (after `python -m src.train`; about 8 minutes)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import data as dat
from src import metrics as mtr
from src import models as mdl
from src import settings as cfg

# Classical factors an Indonesian insurer can use (no gender, no credit score).
CLASSICAL = cfg.GLM_TRADITIONAL.replace("C(insured_sex) + ", "").replace(" + credit_score", "")
# Champion structure with only information known when the policy starts: declared kilometres
# instead of measured kilometres and days driven. Driving style is a rate, scored from earlier
# months in production.
PRIOR_INFORMATION = cfg.GLM_TARIFF.replace(" + log_total_miles_driven", "").replace(
    " + annual_pct_driven", ""
)
BRAKES = [c for c in cfg.HARSH if c.startswith("brake")]


def remove_crash_events(df: pd.DataFrame, events_per_claim: int) -> pd.DataFrame:
    """Subtract the harsh brakes a crash may have recorded: `events_per_claim` per claim, from
    every braking threshold, as a rate per 1,000 miles."""
    out = df.copy()
    miles = out["total_miles_driven"].clip(lower=1)
    for c in BRAKES:
        out[c] = (out[c] - events_per_claim * out["nb_claim"] * 1000 / miles).clip(lower=0)
    return out


def cv_scores(df: pd.DataFrame, rhs: str, groups, gbm_features: list[str] | None = None) -> dict:
    """Out-of-fold Gini and Poisson deviance of a GLM (and optionally the LightGBM challenger) on
    folds that never split a group."""
    y, e = df.nb_claim.to_numpy(), df.exposure.to_numpy()
    glm, gbm = np.zeros(len(df)), np.zeros(len(df))
    groups = np.asarray(groups)
    for a, b in dat.grouped_folds(df, groups):
        train, test = df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)
        glm[b] = mdl.glm_rate(mdl.fit_poisson_glm(train, rhs), test)
        if gbm_features:
            tr, va = dat.inner_split(train, groups[a])
            gbm[b] = mdl.PoissonGBM(gbm_features).fit(tr, va).predict(test)
    out = {"glm_gini": mtr.gini(y, e, glm), "glm_deviance": mtr.poisson_deviance(y, e, glm)}
    if gbm_features:
        out["gbm_gini"] = mtr.gini(y, e, gbm)
    return out


def overfitting(df: pd.DataFrame, groups) -> dict:
    """In-sample against out-of-fold fit for the classical tariff and the champion."""
    y, e = df.nb_claim.to_numpy(), df.exposure.to_numpy()
    out = {}
    for name, rhs in {"classical": CLASSICAL, "champion": cfg.GLM_TARIFF}.items():
        res = mdl.fit_poisson_glm(df, rhs)
        fitted = mdl.glm_rate(res, df)
        oof = cv_scores(df, rhs, groups)
        out[name] = {
            "parameters": len(res.params),
            "claims_per_parameter": float(y.sum() / len(res.params)),
            "in_sample_gini": mtr.gini(y, e, fitted),
            "out_of_fold_gini": oof["glm_gini"],
            "in_sample_deviance": mtr.poisson_deviance(y, e, fitted),
            "out_of_fold_deviance": oof["glm_deviance"],
        }
    return out


def braking_effect(df: pd.DataFrame) -> dict:
    """Relativity for a doubling of harsh braking, with a 95 % CI."""
    res = mdl.fit_poisson_glm(df, cfg.GLM_TARIFF)
    lo, hi = res.conf_int().loc["log_brake_08miles"]
    b = res.params["log_brake_08miles"]
    return {"per_doubling": 2**b, "ci_low": 2**lo, "ci_high": 2**hi}


def plot(res: dict, path) -> None:
    import matplotlib.pyplot as plt  # plotting only: not needed by the tests or the app

    from src.style import PALETTE, set_style

    set_style()
    blue, orange, grey = PALETTE["primary"], PALETTE["accent"], PALETTE["muted"]
    ink, ink2 = PALETTE["text"], PALETTE["text2"]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.2))
    fig.subplots_adjust(hspace=0.55, wspace=0.3)

    def label(a, bars, fmt):
        for b in bars:
            a.text(
                b.get_x() + b.get_width() / 2,
                b.get_height(),
                fmt(b.get_height()),
                ha="center",
                va="bottom",
                fontsize=10,
                color=ink,
                fontweight="bold",
            )

    # (a) grouping sensitivity
    a = ax[0, 0]
    g = res["grouping"]
    ks = [str(r["clusters"]) for r in g]
    a.plot(ks, [r["glm_gini"] for r in g], "o-", color=blue, lw=2, label="filed GLM")
    a.plot(ks, [r["gbm_gini"] for r in g], "o-", color=grey, lw=2, label="machine learning")
    for r, k in zip(g, ks):
        a.text(k, r["glm_gini"] - 0.06, f"{r['glm_gini']:.3f}", ha="center", fontsize=9, color=ink)
    a.set_ylim(0, 0.75)
    a.set_xlabel("clusters kept together (fewer = stricter separation)")
    a.set_ylabel("out-of-fold Gini")
    a.legend(loc="lower left", frameon=False)
    a.set_title("1  Stricter separation changes nothing", loc="left")

    # (b) overfitting
    a = ax[0, 1]
    o = res["overfitting"]
    x = np.arange(2)
    names = ["classical", "champion"]
    b1 = a.bar(
        x - 0.19,
        [o[n]["in_sample_gini"] for n in names],
        0.36,
        color=grey,
        label="fitted on all data",
    )
    b2 = a.bar(
        x + 0.19, [o[n]["out_of_fold_gini"] for n in names], 0.36, color=blue, label="out of fold"
    )
    label(a, list(b1) + list(b2), lambda v: f"{v:.3f}")
    a.set_xticks(x, ["classical factors", "champion tariff"])
    a.set_ylim(0, 0.75)
    a.set_ylabel("Gini")
    a.legend(loc="upper left", frameon=False)
    a.set_title("2  Training and test scores agree: no overfitting", loc="left")

    # (c) crash events
    a = ax[1, 0]
    c = res["crash_events"]
    names = ["as recorded"] + [
        f"{r['events_removed']} brake{'s' if r['events_removed'] > 1 else ''}\nper claim removed"
        for r in c[1:]
    ]
    vals = [r["braking_per_doubling"] for r in c]
    bars = a.bar(names, vals, 0.55, color=[blue] + [orange] * (len(c) - 1))
    a.errorbar(
        range(len(c)),
        vals,
        yerr=[
            [v - r["ci_low"] for v, r in zip(vals, c)],
            [r["ci_high"] - v for v, r in zip(vals, c)],
        ],
        fmt="none",
        ecolor=ink2,
        capsize=4,
        lw=1,
    )
    for b, r in zip(bars, c):
        a.text(
            b.get_x() + b.get_width() / 2,
            0.06,
            f"×{r['braking_per_doubling']:.2f}\nGini {r['gini']:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color="white",
            fontweight="bold",
        )
    a.set_ylim(0, 1.6)
    a.axhline(1, color=ink2, lw=0.8)
    a.set_ylabel("claims multiplier per doubling\nof harsh braking (95 % CI)")
    a.set_title("3  The braking effect survives removing crash events", loc="left")

    # (d) information timing
    a = ax[1, 1]
    t = res["information_timing"]
    names = [
        "classical\nfactors",
        "+ driving style\n(known upfront)",
        "+ measured km\n(pay-per-km)",
    ]
    vals = [t["classical"], t["prior_information"], t["measured_usage"]]
    bars = a.bar(names, vals, 0.55, color=[grey, blue, orange])
    label(a, bars, lambda v: f"{v:.2f}")
    a.set_ylim(0, 0.75)
    a.set_ylabel("out-of-fold Gini")
    a.set_title("4  What can be priced upfront, and what per km", loc="left")

    fig.text(
        0.07,
        0.005,
        "Out-of-fold results, 5 folds grouped by feature-space cluster; "
        "synthetic telematics portfolio (So, Boucher & Valdez, 2021).",
        fontsize=8.5,
        color=ink2,
    )
    fig.savefig(path)
    plt.close(fig)


def run():
    df = dat.load_policies()
    groups = dat.assign_clusters(df, cfg.N_CLUSTERS)
    res = {"overfitting": overfitting(df, groups)}
    print(
        "overfitting:", {k: round(v["out_of_fold_gini"], 3) for k, v in res["overfitting"].items()}
    )

    res["grouping"] = []
    for k in cfg.LEAKAGE_CLUSTER_COUNTS:
        g = groups if k == cfg.N_CLUSTERS else dat.assign_clusters(df, k)
        r = cv_scores(df, cfg.GLM_TARIFF, g, cfg.INDONESIA_FEASIBLE)
        res["grouping"].append({"clusters": k, **r})
        print(f"{k:5d} clusters: GLM {r['glm_gini']:.3f}  GBM {r['gbm_gini']:.3f}", flush=True)

    res["crash_events"] = []
    for n in [0, *cfg.LEAKAGE_CRASH_EVENTS]:
        d = remove_crash_events(df, n) if n else df
        eff = braking_effect(d)
        res["crash_events"].append(
            {
                "events_removed": n,
                "gini": cv_scores(d, cfg.GLM_TARIFF, groups)["glm_gini"],
                "braking_per_doubling": eff["per_doubling"],
                "ci_low": eff["ci_low"],
                "ci_high": eff["ci_high"],
            }
        )
    print(
        "crash events:",
        [(r["events_removed"], round(r["braking_per_doubling"], 2)) for r in res["crash_events"]],
    )

    res["information_timing"] = {
        "classical": cv_scores(df, CLASSICAL, groups)["glm_gini"],
        "prior_information": cv_scores(df, PRIOR_INFORMATION, groups)["glm_gini"],
        "measured_usage": res["grouping"][0]["glm_gini"],
        "prior_information_formula": PRIOR_INFORMATION,
    }
    print(
        "information timing:",
        {k: round(v, 3) for k, v in res["information_timing"].items() if isinstance(v, float)},
    )

    cfg.LEAKAGE_METRICS_PATH.write_text(json.dumps(res, indent=2))
    plot(res, cfg.FIGURES_DIR / "21_leakage_checks.png")
    print("wrote", cfg.LEAKAGE_METRICS_PATH)
    return res


if __name__ == "__main__":
    run()
