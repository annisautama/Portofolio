"""One-page overview figure for the README and the slides: the problem, the fix, and the cost of
waiting.

Usage (after python -m src.train):  python scripts/make_overview.py
Reads reports/metrics/pricing_metrics.json, writes reports/figures/00_overview.png.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import settings as cfg  # noqa: E402
from src.style import PALETTE, set_style  # noqa: E402


def main():
    set_style()
    res = json.loads(cfg.METRICS_PATH.read_text())
    ind, cv = res["indonesia"], res["frequency_cv"]
    blue, orange, grey, ink, ink2 = (
        PALETTE["primary"],
        PALETTE["accent"],
        PALETTE["muted"],
        PALETTE["text"],
        PALETTE["text2"],
    )

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw={"wspace": 0.35})
    fig.subplots_adjust(top=0.78)

    def tidy(ax, title, subtitle):
        ax.set_title(title, loc="left", fontsize=12.5, pad=24)
        ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=9.5, color=ink2)
        ax.grid(axis="x", visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_yticklabels([])

    def label(ax, bars, fmt):
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height(),
                fmt(b.get_height()),
                ha="center",
                va="bottom",
                fontsize=10.5,
                color=ink,
                fontweight="bold",
            )

    # 1 The problem: one flat tariff, very different claims ratios
    ax = axes[0]
    lr = ind["flat_lr_by_quintile"]
    bars = ax.bar(
        ["1\nsafest", "2", "3", "4", "5\nriskiest"], lr, width=0.62, color=[grey] * 4 + [orange]
    )
    label(ax, bars, lambda v: f"{v:.0%}")
    ax.axhline(ind["claims_ratio"], color=ink2, lw=1, ls="--")
    ax.text(
        -0.35,
        ind["claims_ratio"] + 0.03,
        f"book average {ind['claims_ratio']:.0%}",
        fontsize=9,
        color=ink2,
    )
    ax.set_ylim(0, 1.3)
    ax.set_xlabel("Drivers by telematics risk, fifths")
    tidy(ax, "1  The same price hides a 28× gap", "Claims ratio under one flat tariff")

    # 2 The fix: driving data doubles risk ranking
    ax = axes[1]
    names = ["Classical\nfactors", "+ driving\n(filed GLM)", "+ driving\n(machine\nlearning)"]
    vals = [
        cv["glm traditional"]["gini_mean"],
        cv["glm tariff (champion)"]["gini_mean"],
        cv["gbm challenger"]["gini_mean"],
    ]
    bars = ax.bar(names, vals, width=0.62, color=[grey, blue, grey])
    label(ax, bars, lambda v: f"{v:.2f}")
    ax.set_ylim(0, 0.75)
    tidy(ax, "2  Driving data doubles risk ranking", "Gini of claim frequency, out of fold")

    # 3 The cost of waiting: competitors take the safe drivers
    ax = axes[2]
    adv = ind["adverse_selection"]
    names = ["Today"] + [f"{a['switch_rate']:.0%}" for a in adv]
    vals = [ind["claims_ratio"]] + [a["incumbent_lr_after"] for a in adv]
    bars = ax.bar(names, vals, width=0.62, color=[grey] + [orange] * len(adv))
    label(ax, bars, lambda v: f"{v:.0%}")
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("Share of safe drivers lost to a telematics competitor")
    tidy(ax, "3  Waiting has a price", "Claims ratio of an insurer without driving data")

    fig.text(
        0.125,
        0.95,
        "Telematics motor pricing for Indonesia, in three charts",
        fontsize=15,
        fontweight="bold",
        color=ink,
    )
    fig.text(
        0.125,
        -0.10,
        "Source: 100,000-policy telematics portfolio (So, Boucher & Valdez, 2021), "
        "losses scaled to a 40 % motor claims ratio; 5-fold cluster-grouped cross-validation. "
        "Chart 3 is a scenario.",
        fontsize=8.5,
        color=ink2,
    )
    out = cfg.FIGURES_DIR / "00_overview.png"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
