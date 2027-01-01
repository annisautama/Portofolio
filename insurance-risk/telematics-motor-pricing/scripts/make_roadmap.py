"""Adoption roadmap for an insurer: Gantt chart and pilot credibility table.

Usage (from the project root):  python scripts/make_roadmap.py
Durations are planning estimates for a mid-sized Indonesian general insurer, not measured results.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import settings as cfg  # noqa: E402
from src.style import PALETTE, set_style  # noqa: E402

# phase, start month, minimum duration, maximum duration
PHASES = [
    ("0  Discovery and data audit", 0, 1.0, 1.5),
    ("1  Pricing diagnostic on the insurer's own data", 1.5, 2.0, 2.5),
    ("2  Pilot set-up: vendor, consent, local thresholds", 4.0, 2.0, 3.0),
    ("3  Telematics pilot with randomised coaching", 7.0, 6.0, 12.0),
    ("4  Refit, actuarial sign-off, OJK product process", 19.0, 3.0, 4.0),
    ("5  Launch and monitoring", 23.0, 3.0, 3.0),
]
MILESTONES = [
    (4.0, "first business value (no telematics needed)", 1),
    (7.0, "pilot go / no-go", 0),
    (13.0, "interim read: a 6-month pilot ends here", 1),
    (23.0, "telematics tariff in production", 0),
]
FULL_CREDIBILITY_CLAIMS = 1082  # limited fluctuation: P(|error| < 5 %) = 90 %


def pilot_credibility(
    policies=(2000, 5000, 10000), frequencies=(0.05, 0.10), years=1.0
) -> pd.DataFrame:
    rows = []
    for n in policies:
        for f in frequencies:
            claims = n * f * years
            rows.append(
                {
                    "policies": n,
                    "claim frequency": f,
                    "expected claims": claims,
                    "credibility Z": min(1.0, np.sqrt(claims / FULL_CREDIBILITY_CLAIMS)),
                }
            )
    return pd.DataFrame(rows)


def gantt(path: Path) -> None:
    set_style()
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for i, (name, start, dmin, dmax) in enumerate(PHASES):
        y = len(PHASES) - 1 - i
        colour = PALETTE["accent"] if i == 1 else PALETTE["primary"]
        ax.barh(y, dmin, left=start, height=0.55, color=colour)
        if dmax > dmin:
            ax.barh(y, dmax - dmin, left=start + dmin, height=0.55, color=colour, alpha=0.3)
        ax.text(-0.3, y, name, ha="right", va="center", fontsize=10)
    for m, label, level in MILESTONES:
        ax.axvline(m, color="#444444", lw=0.8, ls=":", ymax=0.84 + 0.08 * level)
        ax.text(
            m,
            len(PHASES) - 0.45 + 0.55 * level,
            label,
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#444444",
            bbox=dict(fc="white", ec="none", pad=1),
        )
    ax.set_yticks([])
    ax.set_xlim(0, 26)
    ax.set_ylim(-0.6, len(PHASES) + 0.75)
    ax.set_xlabel("months from project start (light shading: range of the estimate)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    gantt(cfg.FIGURES_DIR / "17_adoption_roadmap.png")
    t = pilot_credibility()
    t.to_csv(cfg.METRICS_DIR / "pilot_credibility.csv", index=False)
    print(t.round(2).to_string(index=False))
