"""Build every number, table and figure of the case study from the two raw files.

Part A, UCI credit card accounts: the PD scorecard (trained on 70 %, tested on 30 %) and the EAD of a credit line.
Part B, Lending Club 36-month loans: LGD, EAD at default, pricing, cut-off and profit, chosen on the 2013 vintage
and checked out of time on the 2014 vintage.
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.credit import config  # noqa: E402
from src.credit import exposure as X  # noqa: E402
from src.credit import features as F  # noqa: E402
from src.credit import loans as L  # noqa: E402
from src.credit import scorecard as S  # noqa: E402

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9a9a9a", "#1F2328"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8c8c8c",
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "figure.dpi": 130,
    }
)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(config.FIGURES / name, bbox_inches="tight")
    plt.close(fig)


# ---- part A: PD and EAD on credit card accounts -------------------------------------------------------------------


def part_a() -> dict:
    A = F.build(F.load())
    y = A[config.TARGET].to_numpy()
    tr, te, ytr, yte = train_test_split(A, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED)
    sc = S.fit_scorecard(tr[F.FEATURES], ytr)
    ch = S.fit_challenger(tr[F.FEATURES], ytr)
    p_sc, p_ch = sc.predict_pd(te), ch.predict_proba(te[F.FEATURES])[:, 1]
    sc.points_table().to_csv(config.TABLES / "scorecard_points.csv", index=False)
    cal = pd.concat({"scorecard": S.calibration_table(yte, p_sc), "challenger": S.calibration_table(yte, p_ch)}, axis=1)
    cal.to_csv(config.TABLES / "calibration_test.csv")
    iv = pd.Series({f: b.iv for f, b in S.woe.fit_all(tr[F.FEATURES], ytr).items()}).sort_values(ascending=False)
    iv.rename("information_value").to_csv(config.TABLES / "information_value.csv")

    d, nd = tr[ytr == 1], tr[ytr == 0]
    ccf_d = X.realised_ccf(d.limit, d.balance_apr, d.balance)
    ccf_tab = X.fit_ccf(d.utilisation_apr, ccf_d)
    ccf_tab.to_csv(config.TABLES / "ccf_by_utilisation.csv")
    ead = X.ead(ccf_tab, te.limit, te.balance)
    # limit action: close the undrawn limit of the riskiest tenth of accounts by scorecard PD (EAD becomes balance)
    top = p_sc >= np.quantile(p_sc, 0.9)
    ead_closed = np.where(top, te.balance, ead)
    el, el_closed = (p_sc * ead).sum(), (p_sc * ead_closed).sum()

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for m, col, mk in (("scorecard", BLUE, "o"), ("challenger", ORANGE, "s")):
        c = cal[m]
        ax.plot(100 * c.predicted_pd, 100 * c.observed_rate, marker=mk, color=col, lw=1.5, ms=8, label=m)
    ax.plot([0, 80], [0, 80], color="#cccccc", lw=1)
    ax.set_xlabel("predicted PD (%), by tenth of test accounts")
    ax.set_ylabel("observed default rate (%)")
    ax.set_title("Both PD models are calibrated on unseen accounts", loc="left")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "01_pd_calibration.png")

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    labels = ["0–25", "25–50", "50–75", "75–90", "90–100"]
    ax.bar(labels, 100 * ccf_tab.ccf, color=BLUE, width=0.6)
    for i, (v, n) in enumerate(zip(ccf_tab.ccf, ccf_tab.accounts)):
        ax.text(i, 100 * v + 0.8, f"{100 * v:.0f} %\n(n={n:,})", ha="center", fontsize=8.5)
    ax.set_xlabel("limit used five months before default (%)")
    ax.set_ylabel("undrawn limit drawn (CCF, %)")
    ax.set_title("Before default, customers draw part of the open limit", loc="left")
    ax.set_ylim(0, 100 * ccf_tab.ccf.max() + 10)
    save(fig, "02_ccf.png")

    return {
        "data": {
            "source": "UCI Default of Credit Card Clients (Yeh & Lien, 2009)",
            "accounts": len(A),
            "train": len(tr),
            "test": len(te),
            "default_rate": float(y.mean()),
        },
        "scorecard": {
            "gini_test": S.gini(yte, p_sc),
            "gini_train": S.gini(ytr, sc.predict_pd(tr)),
            "ks_test": S.ks(yte, p_sc),
            "features": sc.features,
        },
        "challenger": {
            "gini_test": S.gini(yte, p_ch),
            "gini_train": S.gini(ytr, ch.predict_proba(tr[F.FEATURES])[:, 1]),
            "ks_test": S.ks(yte, p_ch),
        },
        "excluded_characteristics": config.EXCLUDED,
        "information_value": iv.round(3).to_dict(),
        "ccf": {
            "by_utilisation": dict(zip(labels, ccf_tab.ccf.round(3))),
            "defaulters_mean": float(np.nanmean(ccf_d)),
            "non_defaulters_mean": float(np.nanmean(X.realised_ccf(nd.limit, nd.balance_apr, nd.balance))),
            "ead_to_balance_test": float(ead.sum() / te.balance.sum()),
            "close_undrawn_top10pct_pd": {
                "expected_loss_saved": float(1 - el_closed / el),
                "undrawn_closed_share": float((ead - ead_closed).sum() / (ead - te.balance).sum()),
            },
        },
    }


# ---- part B: LGD, pricing, cut-off and profit on Lending Club loans ---------------------------------------------


def part_b() -> dict:
    d = L.load()
    dev, oot = d[d.vintage == config.DEVELOPMENT_VINTAGE], d[d.vintage == config.VALIDATION_VINTAGE]
    comp = pd.concat({"2013": L.components(dev), "2014": L.components(oot)}, axis=1)
    comp.to_csv(config.TABLES / "pd_lgd_ead_by_grade.csv")
    grades = pd.concat({"2013": L.by_grade(dev), "2014": L.by_grade(oot)}, axis=1)
    grades.to_csv(config.TABLES / "economics_by_grade.csv")
    pd.concat({"2013": L.cutoff_table(dev), "2014": L.cutoff_table(oot)}, axis=1).to_csv(
        config.TABLES / "cutoff_by_grade.csv"
    )

    # the policy is chosen on 2013 loans only
    keep = L.best_grades(dev)
    reprice = {g: float(max(u, 0.0)) for g, u in L.breakeven_uplift(dev).items()}  # loss-making grades to break even
    policies = {
        "approve_all": (lambda s: s, None),
        "cutoff": (lambda s: s[s.grade.isin(keep)], None),
        "reprice": (lambda s: s, reprice),
    }
    results = {}
    for name, (select, uplift) in policies.items():
        results[name] = {}
        for yr, s in (("2013", dev), ("2014", oot)):
            r = L.summarise(select(s), price_uplift=uplift)
            r["approval_rate"] = float(len(select(s)) / len(s))
            r["appetite"] = L.appetite_status(r)
            r["net_credit_loss"] = float(select(s).ead.sum() - select(s).recovery.sum())
            results[name][yr] = r
    recommended = L.recommend(results, str(config.DEVELOPMENT_VINTAGE))
    attrition = {
        f"{m}_{kind}": L.attrition_to_breach(oot, reprice, "A", m, config.APPETITE[m][i])
        for m in config.APPETITE
        for i, kind in enumerate(("trigger", "limit"))
    }
    need_2014 = L.breakeven_uplift(oot)
    # out-of-time check of the EL framework: 2013 PD x EAD x LGD by grade, applied to the 2014 loans
    lent = oot.groupby("grade").amount_borrowed.sum()
    el_pred = float((comp["2013"].el_share * lent).sum() / lent.sum())
    loss_2014 = float((oot.ead.sum() - oot.recovery.sum()) / lent.sum())

    shown = comp.loc[list("ABCDEF")]  # grade G: 15 loans in 2013, too few to chart
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    titles = ["PD: share of loans charged off", "LGD: share of EAD not recovered", "EAD: share of the loan still owed"]
    for ax, col, title in zip(axes, ["pd", "lgd", "ead_share"], titles):
        for yr, c, off in (("2013", BLUE, -0.2), ("2014", ORANGE, 0.2)):
            ax.bar(np.arange(len(shown)) + off, 100 * shown[yr][col], width=0.4, color=c, label=f"{yr} loans")
        ax.set_xticks(range(len(shown)), shown.index)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Lending Club grade")
    axes[0].set_ylabel("%")
    axes[0].legend(frameon=False)
    save(fig, "03_pd_lgd_ead.png")

    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(6)
    for yr, c, off in (("2013", BLUE, -0.2), ("2014", ORANGE, 0.2)):
        t = grades[yr].reindex(list("ABCDEF"))
        ax.bar(x + off, 100 * (t["yield"] - t.coc), width=0.4, color=c, label=f"{yr} loans")
    cost = 100 * (config.COST_OF_FUNDS + config.OPEX)
    ax.axhline(cost, color=INK, lw=1.2, ls="--")
    ax.text(-0.45, cost + 0.15, f"cost of funds + operating cost: {cost:.0f} %", ha="left", va="bottom", fontsize=9)
    ax.set_xticks(x, list("ABCDEF"))
    ax.set_ylim(0, 12.5)
    ax.set_xlabel("Lending Club grade")
    ax.set_ylabel("interest and fees less net credit loss\n(% of average receivables)")
    ax.set_title("What each grade earns after credit loss, 2013 and 2014 loans", loc="left")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    save(fig, "04_risk_adjusted_yield.png")

    return {
        "data": {
            "source": "Lending Club 36-month loans via OpenML dataset 43502 (CC BY-SA 4.0)",
            "loans": len(d),
            "2013": len(dev),
            "2014": len(oot),
        },
        "components": {yr: comp[yr].round(4).to_dict(orient="index") for yr in ("2013", "2014")},
        "lgd_pooled": {
            yr: float(1 - s[s["default"] == 1].recovery.sum() / s[s["default"] == 1].ead.sum())
            for yr, s in (("2013", dev), ("2014", oot))
        },
        "costs": {"cost_of_funds": config.COST_OF_FUNDS, "opex": config.OPEX},
        "el_out_of_time": {
            "predicted_from_2013": el_pred,
            "realised_2014": loss_2014,
            "under_prediction": loss_2014 / el_pred - 1,
        },
        "policy": {
            "grades_kept": keep,
            "reprice_uplift": reprice,
            "results": results,
            "appetite": {k: {"trigger": t, "limit": lim} for k, (t, lim) in config.APPETITE.items()},
            "recommended": recommended,
            "reprice_attrition_to_breach_2014": attrition,
            "uplift_needed_2014": need_2014.round(4).to_dict(),
        },
    }


def main() -> None:
    for p in (config.FIGURES, config.TABLES, config.REPORTS):
        p.mkdir(parents=True, exist_ok=True)
    m = {"pd_ead": part_a(), "lgd_pricing_profit": part_b()}
    (config.REPORTS / "metrics.json").write_text(json.dumps(m, indent=2, default=float))
    print(json.dumps(m, indent=1, default=float))


if __name__ == "__main__":
    main()
