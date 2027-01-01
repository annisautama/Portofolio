"""Animated map: Jakarta's streets light up minute by minute of walking from the nearest BRT or rail station.

Usage: python scripts/animate.py   (after scripts/analyse.py, which saves the walking distance of every street node)
Writes outputs/figures/05_city_lights_up.gif
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import access as ac  # noqa: E402
from src import config  # noqa: E402

BG, DIM = "#0e1117", "#2a2f3a"
MINUTES = list(range(0, 21)) + [20] * 6  # hold the last frame


def main() -> None:
    nodes = pd.read_parquet(config.PROCESSED / "nodes.parquet")
    edges = pd.read_parquet(config.PROCESSED / "edges.parquet", columns=["u", "v"])
    stops = pd.read_parquet(config.PROCESSED / "stops.parquet")
    pop = pd.read_parquet(config.PROCESSED / "population.parquet")
    node_d = np.load(config.PROCESSED / "node_walk_rapid.npy").astype(float)
    home = ac.home_walk(pop, ac.project(nodes.lon, nodes.lat), node_d)

    idx = pd.Index(nodes.id)
    u, v = idx.get_indexer(edges.u), idx.get_indexer(edges.v)
    lon, lat = nodes.lon.to_numpy(), nodes.lat.to_numpy()
    segs = np.stack([np.c_[lon[u], lat[u]], np.c_[lon[v], lat[v]]], axis=1)
    mins = ac.minutes(np.maximum(node_d[u], node_d[v]))
    fast = stops[stops.brt | stops.rail]
    cmap = plt.get_cmap("magma_r")

    frames = []
    for t in MINUTES:
        fig = plt.figure(figsize=(6.4, 7.2), dpi=100, facecolor=BG)
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.8])
        ax.set_facecolor(BG)
        lit = mins <= t
        ax.add_collection(LineCollection(segs[~lit], colors=DIM, linewidths=0.2))
        if lit.any():
            ax.add_collection(LineCollection(segs[lit], colors=cmap(0.1 + 0.6 * mins[lit] / 20), linewidths=0.35))
        ax.scatter(fast.lon, fast.lat, s=2, color="#4fc3f7", zorder=3)
        ax.set_xlim(lon.min(), lon.max())
        ax.set_ylim(lat.min(), lat.max())
        ax.set_aspect(1 / np.cos(np.radians(-6.2)))
        ax.axis("off")
        share = 1 - ac.share_beyond(pop, home, t) if t else 0.0
        fig.text(0.04, 0.955, "Walking from Jakarta's BRT and rail stations", color="white", fontsize=14, weight="bold")
        fig.text(0.04, 0.905, f"{t} min on foot", color="#f6a26b", fontsize=22, weight="bold")
        fig.text(0.42, 0.908, f"{100 * share:4.1f} % of residents reached", color="white", fontsize=15)
        fig.text(0.04, 0.862, "Streets light up as the walk gets longer. Blue dots: BRT and rail stations.",
                 color="#9aa4b2", fontsize=9)
        fig.text(0.04, 0.012, "Walks along 22,065 km of streets at 1.25 m/s. Data: Overture Maps, Transjakarta GTFS, "
                 "HRSL. Not affiliated with Transjakarta.", color="#6b7482", fontsize=7)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG)
        plt.close(fig)
        frames.append(Image.open(buf).convert("RGB"))

    pal = frames[-1].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    dur = [1400] + [380] * 20 + [500] * 5 + [3500]
    out = config.FIGURES / "05_city_lights_up.gif"
    q[0].save(out, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
