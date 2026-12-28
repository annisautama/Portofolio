"""Build the driver-app prototype: embed the tariff card in a single offline HTML page.

The driving score ranks a driver's style (harsh braking and acceleration) against the portfolio,
so the page also embeds the portfolio quantiles of the driving-style multiplier.

Usage:  python scripts/make_driver_app.py      (after `python -m src.train`)
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data as dat  # noqa: E402
from src import tariff as trf  # noqa: E402

TEMPLATE = ROOT / "app" / "driver_app_template.html"
OUT = ROOT / "app" / "driver_app.html"


def behaviour_quantiles(card: dict) -> list[float]:
    """Portfolio quantiles (0 to 100 %) of the driving-style multiplier vs the typical driver."""
    p, ref = card["params"], card["reference_policy"]
    df = dat.load_policies()

    def style(brake, accel):
        return p["log_brake_08miles"] * np.log1p(brake) + p["log_accel_08miles"] * np.log1p(accel)

    mult = np.exp(
        style(df.brake_08miles, df.accel_08miles)
        - style(ref["brake_08miles"], ref["accel_08miles"])
    )
    return [round(float(x), 6) for x in np.quantile(mult, np.linspace(0, 1, 101))]


def main():
    card = trf.load_card()
    html = TEMPLATE.read_text()
    html = html.replace("__CARD_JSON__", json.dumps(card))
    html = html.replace("__BEHAVIOUR_QUANTILES__", json.dumps(behaviour_quantiles(card)))
    OUT.write_text(html)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
