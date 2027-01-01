"""Overview and pilot-roadmap figures for the README and the business briefing.

Usage (from the project root, after notebooks 08-10):  python scripts/make_briefing_figures.py
Reads the committed ride-hailing tables and reports/final_metrics.json; writes
outputs/figures/00_overview.png and outputs/figures/33_pilot_roadmap.png.
Roadmap durations are planning estimates for a ride-hailing operator, not measured results.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src import ridehail as rh  # noqa: E402

BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#b5b5b5", "#191919", "#666666"

# phase, start month, minimum duration, maximum duration
PHASES = [
    ("0  Data audit, hexagon grid, rain and calendar", 0.0, 0.5, 1.0),
    ("1  Day-ahead forecast and shortage map on the operator's trips", 1.0, 1.5, 2.0),
    ("2  Offline backtest of the where-to-wait rule", 3.0, 1.0, 1.5),
    ("3  Switchback pilot in one city: suggestion in the driver app", 4.5, 2.0, 3.0),
    ("4  Roll-out to more cities, monthly monitoring", 7.5, 3.0, 3.0),
]
MILESTONES = [
    (3.0, "first value: forecast in daily operations", 1),
    (4.5, "pilot go / no-go", 0),
    (7.5, "pilot read: earnings per online hour", 1),
]


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "font.family": "Inter",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 12, "axes.edgecolor": "#9c9c9c",
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    })


def requests_per_dropoff() -> pd.DataFrame:
    """Weekday requests per drop-off by archetype and hour, from the committed ride-hail profile."""
    prof = rh.load_profile()
    arch = pd.read_csv(config.TABLES_DIR / "zone_archetypes.csv").set_index("zone")["archetype"]
    prof["archetype"] = prof["zone"].map(arch)
    wd = prof[prof["weekend"] == 0].groupby(["archetype", "hour"])[["pickups", "dropoffs"]].sum()
    return (wd["pickups"] / wd["dropoffs"]).unstack("archetype")


def overview(path: Path) -> None:
    m = json.loads((config.REPORTS_DIR / "final_metrics.json").read_text())["ride_hailing"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw={"wspace": 0.35})
    fig.subplots_adjust(top=0.78)

    def tidy(ax, title, subtitle, hide_y=True):
        ax.set_title(title, loc="left", fontsize=12.5, pad=24)
        ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK2)
        ax.grid(axis="x", visible=False)
        if hide_y:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.set_yticklabels([])

    def label(ax, bars, fmt):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt(b.get_height()), ha="center",
                    va="bottom", fontsize=10.5, color=INK, fontweight="bold")

    # 1 Shortages move through the day
    ax = axes[0]
    ratio = requests_per_dropoff()
    for a in ratio.columns:
        if a not in ("Outer-Borough Residential", "Gateways & Pick-up Hubs"):
            ax.plot(ratio.index, ratio[a], color=GREY, lw=1.2, alpha=0.7)
    ax.plot(ratio.index, ratio["Outer-Borough Residential"], color=BLUE, lw=2.4)
    ax.plot(ratio.index, ratio["Gateways & Pick-up Hubs"], color=ORANGE, lw=2.4)
    ax.axhline(1, color=INK2, lw=1, ls="--")
    ax.text(7.2, 1.85, "homes,\nearly morning", color=BLUE, fontsize=9.5)
    ax.text(23, 1.62, "airports and hubs,\nlate evening", color=ORANGE, fontsize=9.5, ha="right")
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_xlim(0, 23)
    ax.set_ylim(0, 2.4)
    ax.set_xlabel("Hour of a weekday (other archetypes in grey)")
    tidy(ax, "1  Drivers go missing at opposite times", "Uber / Lyft requests per drop-off (1 = balanced)",
         hide_y=False)

    # 2 A day-ahead forecast
    ax = axes[1]
    w = m["forecast"]["wape_zone_hour_pct"]
    bars = ax.bar(["Same hour\nlast week", "4-week\nsame-hour mean", "LightGBM,\nday-ahead"],
                  [w["seasonal_naive"], w["four_week_mean"], w["lightgbm"]], width=0.62, color=[GREY, GREY, BLUE])
    label(ax, bars, lambda v: f"{v:.1f}%")
    ax.set_ylim(0, 27)
    tidy(ax, "2  Tomorrow, a third less error", "Forecast error per zone and hour (WAPE), Nov-Dec 2024")

    # 3 Where to wait
    ax = axes[2]
    p = m["positioning"]["requests_per_dropoff"]
    bars = ax.bar(["Stay", "Busiest\nnearby", "Score\nrule", "Oracle"],
                  [p["Stay"], p["Busiest neighbour"], p["Score, move only if +25%"], p["Oracle"]], width=0.62,
                  color=[GREY, GREY, ORANGE, "#fbc9ad"])
    label(ax, bars, lambda v: f"{v:.2f}")
    ax.set_ylim(0, 2.05)
    tidy(ax, f"3  One zone over: +{m['positioning']['gain_vs_stay_pct']:.0f}% requests",
         "Requests per free driver where the driver waits, Nov-Dec 2024")

    fig.text(0.125, 0.95, "Where should a ride-hailing driver wait? New York in three charts", fontsize=15,
             fontweight="bold", color=INK)
    fig.text(0.125, -0.06, "Source: NYC TLC high-volume for-hire trip records, 2024 (229 M Uber and Lyft trips). "
             "Charts 2-3 are scored on November-December 2024, never used to build the models. "
             "Score rule: move one zone only if 25% better. Oracle = knows the real outcome.", fontsize=8.5, color=INK2)
    fig.savefig(path)
    plt.close(fig)


def roadmap(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for i, (name, start, dmin, dmax) in enumerate(PHASES):
        y = len(PHASES) - 1 - i
        colour = ORANGE if i == 1 else BLUE
        ax.barh(y, dmin, left=start, height=0.55, color=colour)
        if dmax > dmin:
            ax.barh(y, dmax - dmin, left=start + dmin, height=0.55, color=colour, alpha=0.3)
        ax.text(-0.2, y, name, ha="right", va="center", fontsize=10)
    for x, text, level in MILESTONES:
        ax.axvline(x, color="#444444", lw=0.8, ls=":", ymax=0.84 + 0.08 * level)
        ax.text(x, len(PHASES) - 0.45 + 0.55 * level, text, ha="center", va="bottom", fontsize=8.5,
                color="#444444", bbox=dict(fc="white", ec="none", pad=1))
    ax.set_yticks([])
    ax.set_xlim(0, 11)
    ax.set_ylim(-0.6, len(PHASES) + 0.75)
    ax.set_xlabel("months from project start (light shading: range of the estimate)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    set_style()
    overview(config.FIGURES_DIR / "00_overview.png")
    roadmap(config.FIGURES_DIR / "33_pilot_roadmap.png")
    print("wrote 00_overview.png and 33_pilot_roadmap.png")
