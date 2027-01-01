"""Animate the cut-off sweep: approve grade A, then A-B, ... A-G, and watch the loss ratios and ROA move.

Reads outputs/tables/cutoff_by_grade.csv (written by run_all.py) and writes outputs/figures/07_cutoff_sweep.gif.
"""

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from credit import config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, GREY, BLUE, ORANGE, RED = "#1F2A37", "#9AA5B1", "#1F5FA8", "#D9822B", "#B42318"
YEARS = {"2013": BLUE, "2014": ORANGE}


def frame(t: pd.DataFrame, upto: dict) -> Image.Image:
    grades = list(t.index)
    x = range(len(grades))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=100)
    panels = [
        ("wo_anr", "WO / ANR", config.APPETITE["wo_anr"]),
        ("coc", "Cost of Credit", config.APPETITE["coc"]),
        ("roa", "ROA after loss and cost", (0.010, 0.0)),
    ]
    for ax, (col, title, (trig, lim)) in zip(axes, panels):
        ax.axhline(100 * trig, color=ORANGE, ls="--", lw=1)
        ax.axhline(100 * lim, color=RED, ls="-", lw=1)
        ax.text(len(grades) - 0.6, 100 * trig, " trigger", color=ORANGE, va="bottom", fontsize=8)
        ax.text(len(grades) - 0.6, 100 * lim, " limit", color=RED, va="bottom", fontsize=8)
        for yr, color in YEARS.items():
            n = upto.get(yr, 0)
            if n == 0:
                continue
            v = 100 * t[(yr, col)].values[:n]
            ax.plot(list(x)[:n], v, color=color, lw=2, marker="o", ms=5, label=f"{yr} loans")
        ax.set_xticks(list(x), [f"A–{g}" if g != "A" else "A" for g in grades], fontsize=8)
        ax.set_xlim(-0.4, len(grades) + 0.6)
        lo = 100 * min(t.xs(col, axis=1, level=1).min().min(), lim, trig)
        hi = 100 * max(t.xs(col, axis=1, level=1).max().max(), lim, trig)
        pad = 0.08 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f"{title} (%)", loc="left", fontsize=10, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK, labelsize=8)
        ax.grid(axis="y", color="#E4E7EB", lw=0.8)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(
        "Widen the cut-off one grade at a time: losses rise, and on 2014 loans ROA never clears zero",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.supxlabel("grades approved", fontsize=9, color=GREY)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=64)


def main() -> None:
    t = pd.read_csv(ROOT / "outputs/tables/cutoff_by_grade.csv", header=[0, 1], index_col=0)
    t = t.iloc[1:] if t.index[0] == "approve_down_to" else t
    n = len(t)
    steps = [{"2013": k} for k in range(1, n + 1)] + [{"2013": n, "2014": k} for k in range(1, n + 1)]
    frames = [frame(t, s) for s in steps]
    durations = [700] * len(frames)
    durations[n - 1] = durations[-1] = 2400
    out = ROOT / "outputs/figures/07_cutoff_sweep.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(out, f"{out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
