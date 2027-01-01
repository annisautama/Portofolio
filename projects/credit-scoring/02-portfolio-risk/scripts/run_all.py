"""Build every number, table, figure and the risk committee report of the portfolio risk part."""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portfolio import appetite, book, config, ecl, report, rollrate, vintage  # noqa: E402

BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#1F2328", "#8c8c8c"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GREY,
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


def lifetime_economics(d: pd.DataFrame) -> dict:
    anr = d.anr_years.sum()
    revenue = (d.interest_paid + d.late_fees_paid).sum()
    net = d.net_loss.sum()
    return {
        "cost_of_credit": float(net / anr),
        "wo_anr": float(d.ead.sum() / anr),
        "roa": float((revenue - net - (config.COST_OF_FUNDS + config.OPEX) * anr) / anr),
    }


def main() -> None:
    for p in (config.FIGURES, config.TABLES, config.REPORTS):
        p.mkdir(parents=True, exist_ok=True)
    d = book.load()
    hist, cur = d[d.year == 2013], d[d.year == 2014]

    # ---- vintage ---------------------------------------------------------------------------------------------
    v = vintage.curves(d)
    v.columns = v.columns.astype(str)
    v.to_csv(config.TABLES / "vintage_cumulative_default.csv")
    vy = vintage.curves(d, by="year")
    vg = vintage.curves(d, by="grade", value="loss")
    vy.to_csv(config.TABLES / "vintage_by_year.csv")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for col in v.columns:
        ax.plot(v.index, 100 * v[col], color=BLUE if col.startswith("2013") else ORANGE, lw=0.9, alpha=0.55)
    for yr, c in ((2013, BLUE), (2014, ORANGE)):
        ax.plot(vy.index, 100 * vy[yr], color=c, lw=2.6, label=f"{yr} loans (thin lines: each month issued)")
        ax.text(
            vy.index[-1] + 0.6,
            100 * vy[yr].iloc[-1],
            f"{yr}: {100 * vy[yr].iloc[-1]:.1f} %",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_xlabel("months on book")
    ax.set_ylabel("loans defaulted so far (%)")
    ax.set_title("Loans issued in 2014 default more than loans issued in 2013", loc="left")
    ax.set_xlim(0, 48)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "01_vintage_curves.png")

    # ---- roll rates --------------------------------------------------------------------------------------------
    cards = rollrate.load()
    rr = rollrate.matrix(cards)
    rr_bal = rollrate.matrix(cards, weight="balance")
    rr.to_csv(config.TABLES / "roll_rate_accounts.csv")
    rr_bal.to_csv(config.TABLES / "roll_rate_balance.csv")
    wo12 = rollrate.write_off_probability(rr)
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.imshow(rr.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            val = rr.iat[i, j]
            ax.text(
                j, i, f"{100 * val:.1f} %", ha="center", va="center", fontsize=10, color="white" if val > 0.55 else INK
            )
    short = ["Current", "1-2 late", "3-5 late", "6+ late"]
    ax.set_xticks(range(4), short)
    ax.set_yticks(range(4), short)
    ax.set_xlabel("next month")
    ax.set_ylabel("this month")
    ax.set_title("Roll rates: where card accounts are a month later", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "02_roll_rates.png")

    # ---- ECL -----------------------------------------------------------------------------------------------------
    params = ecl.calibrate(hist)
    snap = book.snapshot(cur, config.REPORTING_DATE)
    e = ecl.allowance(snap, params)
    stage = ecl.by_stage(snap, e)
    stage.to_csv(config.TABLES / "ecl_by_stage.csv")
    scen = ecl.weighted(snap, params)
    bt = ecl.backtest(snap, e, booked=scen["weighted"])  # the booked allowance is the probability-weighted ECL
    bt["shortfall"] = bt["realised_loss_12m_stage1_plus_delinquent"] / bt["ecl_allowance"] - 1
    bt["overlay"] = max(bt["realised_loss_12m_stage1_plus_delinquent"] - bt["ecl_allowance"], 0.0)
    snap0 = book.snapshot(hist, config.CALIBRATION_DATE)
    bt_in = ecl.backtest(snap0, ecl.allowance(snap0, params), booked=ecl.weighted(snap0, params)["weighted"])
    by_grade = pd.DataFrame({"balance": snap.groupby("grade").balance.sum(), "ecl": e.groupby(snap.grade).ecl.sum()})
    by_grade["coverage"] = by_grade.ecl / by_grade.balance
    by_grade.to_csv(config.TABLES / "ecl_by_grade.csv")

    # ---- stress --------------------------------------------------------------------------------------------------
    base_life = float(e.ecl_lifetime.sum())
    stress = {"Base": {"ecl": float(e.ecl.sum()), "lifetime_loss": base_life}}
    booked = scen["weighted"]  # stress is measured against the allowance actually held
    for name, s in config.STRESS.items():
        es = ecl.allowance(snap, params, pd_mult=s["pd_mult"], lgd_add=s["lgd_add"])
        stress[name] = {"ecl": float(es.ecl.sum()), "lifetime_loss": float(es.ecl_lifetime.sum())}
    econ = lifetime_economics(cur)
    for s in stress.values():
        s["ecl_increase"] = s["ecl"] / booked - 1
        s["cost_of_credit"] = econ["cost_of_credit"] * s["lifetime_loss"] / base_life
        s["roa"] = econ["roa"] - (s["cost_of_credit"] - econ["cost_of_credit"])
    pd.DataFrame(stress).T.to_csv(config.TABLES / "stress_test.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axes[0]
    vals = [bt["ecl_allowance"], bt["realised_loss_12m_stage1_plus_delinquent"]]
    ax.bar(
        ["ECL allowance, probability-\nweighted (2015-06-30)", "loss that followed\n(same horizon)"],
        np.array(vals) / 1e6,
        color=[BLUE, GREY],
        width=0.55,
    )
    for i, val in enumerate(vals):
        ax.text(i, val / 1e6 + 1, f"${val / 1e6:.1f} M", ha="center", fontsize=10)
    ax.set_ylabel("US$ million")
    ax.set_title("Backtest: allowance vs actual loss", loc="left")
    ax.set_ylim(0, max(vals) / 1e6 * 1.2)
    ax = axes[1]
    names = ["Booked (weighted)"] + [n for n in stress if n != "Base"]
    ecls = [booked / 1e6] + [stress[n]["ecl"] / 1e6 for n in names[1:]]
    ax.barh(names[::-1], ecls[::-1], color=[ORANGE] * 3 + [BLUE], height=0.55)
    for i, n in enumerate(names[::-1]):
        ax.text(
            ecls[::-1][i] + 1,
            i,
            f"${stress[n]['ecl'] / 1e6:.0f} M  (+{100 * stress[n]['ecl_increase']:.0f} %)"
            if n in stress
            else f"${booked / 1e6:.1f} M",
            va="center",
            fontsize=9.5,
        )
    ax.set_xlabel("ECL allowance, US$ million")
    ax.set_title("Stress test of the allowance", loc="left")
    ax.set_xlim(0, max(ecls) * 1.35)
    save(fig, "03_ecl_backtest_stress.png")

    # ---- risk appetite --------------------------------------------------------------------------------------------
    bal = snap.balance.sum()
    metrics = {
        **econ,
        "stage2_ratio": float(stage.loc[2, "share_of_balance"]),
        "stage3_ratio": float(stage.loc[3, "share_of_balance"]),
        "coverage": float(scen["weighted"] / bal),
        "share_grade_d_to_g": float(snap[snap.grade >= "D"].balance.sum() / bal),
    }
    dash = appetite.dashboard(metrics)
    dash.to_csv(config.TABLES / "risk_appetite.csv", index=False)

    out = {
        "data": {
            "loans": len(d),
            "history_2013": len(hist),
            "book_2014": len(cur),
            "cards": len(cards),
            "reporting_date": config.REPORTING_DATE,
        },
        "vintage": {
            "cum_default_final": {str(k): float(vy[k].iloc[-1]) for k in vy.columns},
            "cum_default_12m": {str(k): float(vy[k].loc[12]) for k in vy.columns},
            "net_loss_by_grade": vg.iloc[-1].round(4).to_dict(),
        },
        "roll_rates": {
            "accounts": rr.round(4).to_dict(),
            "flow": rollrate.flow_rates(rr).round(4).to_dict(),
            "write_off_12m": wo12.round(4).to_dict(),
        },
        "ecl": {
            "book_loans": len(snap),
            "book_balance": float(bal),
            "stages": stage.round(4).to_dict(orient="index"),
            "parameters": {"pd_delinquent": params.pd_delinquent, "lgd": params.lgd.round(4).to_dict()},
            "backtest_out_of_sample": bt,
            "backtest_in_sample": bt_in,
            "scenarios": scen,
        },
        "stress": stress,
        "economics_2014": econ,
        "appetite": dash.to_dict(orient="records"),
    }
    (config.REPORTS / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    (config.REPORTS / "risk_committee_report.md").write_text(report.committee(out))
    print(json.dumps({k: out[k] for k in ("ecl", "stress", "appetite")}, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
