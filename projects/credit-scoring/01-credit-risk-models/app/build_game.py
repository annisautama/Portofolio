"""Write app/would_you_lend.html: a one-file game on real Lending Club loans issued in 2014.

The player sees what a lender saw at the time (grade, rate, amount, purpose, and the charge-off rate of that grade on
2013 loans), decides to lend or decline, and then sees what really happened to the loan and what it earned after the
cost of funds and operating cost.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.credit import config  # noqa: E402
from src.credit import loans as L  # noqa: E402

POOL = 1200  # loans embedded in the page; each game draws 12 of them


def months_between(start, end) -> np.ndarray:
    s, e = start.str[:7], end.str[:7]
    return (e.str[:4].astype(int) - s.str[:4].astype(int)) * 12 + e.str[5:7].astype(int) - s.str[5:7].astype(int)


def payload() -> dict:
    d = L.load()
    dev, oot = d[d.vintage == config.DEVELOPMENT_VINTAGE], d[d.vintage == config.VALIDATION_VINTAGE]
    cost = config.COST_OF_FUNDS + config.OPEX
    reprice = {g: max(u, 0.0) for g, u in L.breakeven_uplift(dev).items()}  # the recommended policy, set on 2013
    oot = oot.assign(
        profit=oot.revenue - (oot.ead - oot.recovery) - cost * oot.anr_years,
        months=months_between(oot.origination_date, oot.last_payment_date.fillna(oot.origination_date)),
    )
    pool = oot.sample(POOL, random_state=config.SEED)  # same grade mix as the 2014 book
    loans = [
        {
            "g": r.grade,
            "rate": round(float(r.borrower_rate), 4),
            "amt": int(r.amount_borrowed),
            "inst": round(float(r.installment), 2),
            "purpose": r.listing_title.replace("_", " "),
            "default": int(r["default"]),
            "months": int(r.months),
            "paid": round(float(r.principal_paid + r.interest_paid + r.late_fees_paid + r.recovery), 2),
            "interest": round(float(r.revenue), 2),
            "loss": round(float(r.ead - r.recovery), 2),
            "cost": round(float(cost * r.anr_years), 2),
            "profit": round(float(r.profit), 2),
            "uplift": round(float(reprice.get(r.grade, 0.0) * r.anr_years), 2),
        }
        for _, r in pool.iterrows()
    ]
    by = L.by_grade(oot)
    keep = L.best_grades(dev)
    return {
        "loans": loans,
        "pd2013": L.components(dev).pd.round(3).to_dict(),
        "book": {
            "loans": int(len(oot)),
            "grades": {
                g: {"loans": int(r.loans), "default": round(float(r.default_rate), 4), "roa": round(float(r.roa), 4)}
                for g, r in by.iterrows()
            },
            "roa_all": round(L.summarise(oot)["roa"], 4),
            "roa_policy": round(L.summarise(oot, price_uplift=reprice)["roa"], 4),
            "roa_decline": round(L.summarise(oot[oot.grade.isin(keep)])["roa"], 4),
            "wo_decline": round(L.summarise(oot[oot.grade.isin(keep)])["wo_anr"], 4),
            "wo_limit": config.APPETITE["wo_anr"][1],
            "uplift_a": round(reprice["A"], 4),
        },
        "cost": cost,
    }


def main() -> None:
    html = (config.APP / "game_template.html").read_text()
    out = config.APP / "would_you_lend.html"
    out.write_text(html.replace("/*DATA*/null", json.dumps(payload(), separators=(",", ":"))))
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
