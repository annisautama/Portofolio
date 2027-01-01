"""Write app/pricing_cutoff_simulator.html: a one-file cut-off and pricing simulator on the Lending Club loans."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.credit import config  # noqa: E402
from src.credit import loans as L  # noqa: E402


def payload() -> dict:
    d = L.load()
    m = json.loads((config.REPORTS / "metrics.json").read_text())["lgd_pricing_profit"]
    out = {}
    for yr in (config.DEVELOPMENT_VINTAGE, config.VALIDATION_VINTAGE):
        s = d[d.vintage == yr]
        g = s.groupby("grade")
        out[str(yr)] = {
            gr: {
                "loans": int(g.size()[gr]),
                "defaults": int(g["default"].sum()[gr]),
                "lent": float(g.amount_borrowed.sum()[gr]),
                "anr": float(g.anr_years.sum()[gr]),
                "revenue": float(g.revenue.sum()[gr]),
                "wo": float(g.ead.sum()[gr]),
                "recovery": float(g.recovery.sum()[gr]),
                "rate": float(g.borrower_rate.mean()[gr]),
            }
            for gr in L.GRADES
            if gr in g.size().index
        }
    return {
        "vintages": out,
        "grades": L.GRADES,
        "costs": m["costs"],
        "policy": {
            "keep": m["policy"]["grades_kept"],
            "reprice": m["policy"]["reprice_uplift"],
            "recommended": m["policy"]["recommended"],
            "appetite": m["policy"]["appetite"],
        },
    }


def main() -> None:
    html = (config.APP / "template.html").read_text().replace("__DATA__", json.dumps(payload()))
    out = config.APP / "pricing_cutoff_simulator.html"
    out.write_text(html)
    print("wrote", out, f"{out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
