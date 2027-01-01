"""Lending Club 36-month loans: realised PD, LGD and EAD, and the economics of a cut-off and a price.

Every loan in the file has run to the end: it was repaid (COMPLETED) or charged off (CHARGEOFF). Amounts are
lifetime cash flows, so the portfolio measures below are realised, not modelled.
"""

import numpy as np
import pandas as pd

from . import config

GRADES = list("ABCDEFG")


def load(path=config.LOANS) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d[d.loan_status_description.isin(["COMPLETED", "CHARGEOFF"])].copy()
    d["vintage"] = d.origination_date.str[:4].astype(int)
    d["default"] = (d.loan_status_description == "CHARGEOFF").astype(int)
    # exposure at default: principal still owed when the loan was charged off
    d["ead"] = np.where(d.default == 1, d.amount_borrowed - d.principal_paid, 0.0)
    d["recovery"] = np.where(d.default == 1, d.debt_sale_proceeds_received, 0.0)
    # average receivables x years on book: interest paid = rate x average balance x years
    d["anr_years"] = d.interest_paid / d.borrower_rate
    d["revenue"] = d.interest_paid + d.late_fees_paid
    return d.reset_index(drop=True)


def components(d: pd.DataFrame, by: str = "grade") -> pd.DataFrame:
    """PD, LGD and EAD by group, and expected loss from them against the loss that happened."""
    g = d.groupby(by)
    bad = d[d.default == 1].groupby(by)
    t = pd.DataFrame(
        {
            "loans": g.size(),
            "rate": g.borrower_rate.mean(),
            "pd": g["default"].mean(),
            "ead_share": bad.ead.sum() / bad.amount_borrowed.sum(),  # EAD as a share of the amount lent
            "lgd": 1 - bad.recovery.sum() / bad.ead.sum(),
        }
    )
    t["el_share"] = t.pd * t.ead_share * t.lgd  # expected loss per unit lent
    t["loss_share"] = (g.ead.sum() - g.recovery.sum()) / g.amount_borrowed.sum()
    return t


def summarise(d: pd.DataFrame, cost_of_funds=config.COST_OF_FUNDS, opex=config.OPEX, price_uplift=None) -> dict:
    """Portfolio ratios on average receivables (ANR).

    WO / ANR: principal charged off. Cost of Credit: charge-offs less recoveries. Profit: interest and fees less net
    credit loss, cost of funds and operating cost. `price_uplift` (grade -> extra annual rate) reprices revenue.
    """
    anr = d.anr_years.sum()
    revenue = d.revenue.sum()
    if price_uplift:
        up = d.grade.map(price_uplift).fillna(0.0)
        revenue += (up * d.anr_years).sum()
    wo = d.ead.sum()
    net_loss = wo - d.recovery.sum()
    profit = revenue - net_loss - (cost_of_funds + opex) * anr
    return {
        "loans": int(len(d)),
        "default_rate": float(d["default"].mean()),
        "wo_anr": float(wo / anr),
        "coc": float(net_loss / anr),
        "yield": float(revenue / anr),
        "roa": float(profit / anr),
        "profit": float(profit),
        "anr_years": float(anr),
    }


def by_grade(d: pd.DataFrame, **kw) -> pd.DataFrame:
    return pd.DataFrame({g: summarise(s, **kw) for g, s in d.groupby("grade")}).T


def cutoff_table(d: pd.DataFrame, **kw) -> pd.DataFrame:
    """Approve grades A down to each grade in turn."""
    rows = []
    for g in GRADES:
        s = summarise(d[d.grade <= g], **kw)
        s["approve_down_to"] = g
        s["approval_rate"] = float((d.grade <= g).mean())
        rows.append(s)
    return pd.DataFrame(rows).set_index("approve_down_to")


def _thin_grades_follow(values: dict, counts: pd.Series, min_loans: int) -> dict:
    """A grade with fewer than min_loans loans is too thin to judge: it takes the decision of the grade above it."""
    out, prev = {}, None
    for g in GRADES:
        if g not in counts.index:
            continue
        out[g] = values[g] if counts[g] >= min_loans or prev is None else out[prev]
        prev = g
    return out


def best_grades(d: pd.DataFrame, min_loans: int = config.MIN_LOANS_PER_GRADE, **kw) -> list:
    """Grades whose own risk-adjusted return covers the costs: the profit-maximising set, grade by grade."""
    t = by_grade(d, **kw)
    decision = _thin_grades_follow({g: t.loc[g, "profit"] > 0 for g in t.index}, d.grade.value_counts(), min_loans)
    return [g for g in GRADES if decision.get(g, False)]


def appetite_status(summary: dict, appetite: dict = config.APPETITE) -> dict:
    """Green, amber (above the early-warning trigger) or red (above the limit) for each loss ratio."""
    return {
        k: "red" if summary[k] > limit else "amber" if summary[k] > trigger else "green"
        for k, (trigger, limit) in appetite.items()
    }


def recommend(results: dict, year: str) -> str:
    """The policy with the highest ROA in `year` whose loss ratios stay inside the early-warning triggers there."""
    inside = [n for n, r in results.items() if all(v == "green" for v in appetite_status(r[year]).values())]
    return max(inside, key=lambda n: results[n][year]["roa"])


def attrition_to_breach(d: pd.DataFrame, uplift: dict, lost_grade: str, metric: str, level: float) -> float:
    """Share of `lost_grade` loans that may walk away after repricing before `metric` reaches `level`."""
    rest, g = d[d.grade != lost_grade], d[d.grade == lost_grade]
    num = {"wo_anr": lambda x: x.ead.sum(), "coc": lambda x: x.ead.sum() - x.recovery.sum()}[metric]
    keep = (level * rest.anr_years.sum() - num(rest)) / (num(g) - level * g.anr_years.sum())
    return float(min(max(1 - keep, 0.0), 1.0))


def breakeven_uplift(
    d: pd.DataFrame, cost_of_funds=config.COST_OF_FUNDS, opex=config.OPEX, min_loans: int = config.MIN_LOANS_PER_GRADE
) -> pd.Series:
    """Extra annual rate each grade needs for its profit to be zero (negative = room to cut the price)."""
    t = by_grade(d, cost_of_funds=cost_of_funds, opex=opex)
    return pd.Series(_thin_grades_follow((-t.roa).to_dict(), d.grade.value_counts(), min_loans))
