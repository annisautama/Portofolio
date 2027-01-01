"""Animated map: one weekday in New York, hour by hour, where ride-hailing drivers go missing.

Colour = requests per drop-off in each taxi zone and hour (Uber and Lyft, 2024 weekdays). Above 1, more riders ask for
a trip than drivers become free there; below 1, freed drivers pile up.

Usage: python scripts/animate_day.py   (needs data/processed/rh_profile.parquet and data/zones/taxi_zones.geojson)
Writes outputs/figures/36_a_day_in_new_york.gif
"""
from __future__ import annotations

import io
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BG, INK, MUTED = "#0e1117", "#ffffff", "#9aa4b2"
MIN_DROPOFFS = 200  # zone-hours with fewer drop-offs over the year are too thin to colour


def main() -> None:
    p = pd.read_parquet(ROOT / "data" / "processed" / "rh_profile.parquet")
    p = p[p.weekend == 0].groupby(["zone", "hour"])[["pickups", "dropoffs"]].sum().reset_index()
    p["ratio"] = np.where(p.dropoffs >= MIN_DROPOFFS, p.pickups / p.dropoffs.clip(lower=1), np.nan)
    city = p.groupby("hour")[["pickups", "dropoffs"]].sum()
    zones = gpd.read_file(ROOT / "data" / "zones" / "taxi_zones.geojson")
    key = "LocationID" if "LocationID" in zones else "location_id"
    zones = zones[zones[key].astype(int) <= 263].to_crs(2263)
    zones[key] = zones[key].astype(int)

    cmap = plt.get_cmap("RdBu_r")
    norm = TwoSlopeNorm(vmin=0.4, vcenter=1.0, vmax=2.2)
    frames = []
    for h in list(range(24)) + [23]:
        r = p[p.hour == h].set_index("zone").ratio
        z = zones.assign(ratio=zones[key].map(r))
        fig = plt.figure(figsize=(6.4, 7.6), dpi=100, facecolor=BG)
        ax = fig.add_axes([0.02, 0.2, 0.96, 0.62])
        ax.set_facecolor(BG)
        z[z.ratio.isna()].plot(ax=ax, color="#1c212b", edgecolor=BG, linewidth=0.2)
        z[z.ratio.notna()].plot(ax=ax, column="ratio", cmap=cmap, norm=norm, edgecolor=BG, linewidth=0.2)
        ax.axis("off")
        fig.text(0.04, 0.955, "A weekday in New York: where drivers go missing", color=INK, fontsize=13.5, weight="bold")
        fig.text(0.04, 0.9, f"{h:02d}:00", color="#f6a26b", fontsize=26, weight="bold")
        fig.text(0.3, 0.922, "red: more requests than freed drivers\nblue: freed drivers pile up", color=MUTED,
                 fontsize=9.5, linespacing=1.4, va="top")
        # city-wide requests by hour, with the current hour marked
        ax2 = fig.add_axes([0.08, 0.06, 0.86, 0.11])
        ax2.set_facecolor(BG)
        ax2.fill_between(city.index, city.pickups / 1e6, color="#3a4250")
        ax2.plot(city.index, city.pickups / 1e6, color="#c9d3e0", lw=1)
        ax2.axvline(h, color="#f6a26b", lw=2)
        ax2.set_xlim(0, 23)
        ax2.set_xticks([0, 6, 12, 18, 23], ["00", "06", "12", "18", "23"], color=MUTED, fontsize=8)
        ax2.set_yticks([])
        for s in ax2.spines.values():
            s.set_visible(False)
        ax2.set_title("requests across the city, by hour", color=MUTED, fontsize=8, loc="left")
        cax = fig.add_axes([0.6, 0.845, 0.34, 0.015])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
        cb.set_ticks([0.5, 1.0, 1.5, 2.0])
        cb.ax.tick_params(colors=MUTED, labelsize=7)
        cb.outline.set_visible(False)
        fig.text(0.6, 0.868, "requests per drop-off", color=MUTED, fontsize=8)
        fig.text(0.04, 0.008, "229 M Uber and Lyft trips, NYC TLC 2024. Not affiliated with any ride-hailing company.",
                 color="#6b7482", fontsize=7)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG)
        plt.close(fig)
        frames.append(Image.open(buf).convert("RGB"))

    pal = frames[5].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    out = ROOT / "outputs" / "figures" / "36_a_day_in_new_york.gif"
    q[0].save(out, save_all=True, append_images=q[1:], duration=[650] * 24 + [2500], loop=0, optimize=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
