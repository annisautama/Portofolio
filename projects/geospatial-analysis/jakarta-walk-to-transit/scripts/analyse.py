"""Walk-to-transit analysis: headline numbers, tables and figures.

Usage: python scripts/analyse.py   (after scripts/build_data.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import access as ac  # noqa: E402
from src import config  # noqa: E402
from src import network as nw  # noqa: E402

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#b5b5b5", "#1F2328"
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def load():
    nodes = pd.read_parquet(config.PROCESSED / "nodes.parquet")
    edges = pd.read_parquet(config.PROCESSED / "edges.parquet", columns=["u", "v", "length_m", "class"])
    stops = pd.read_parquet(config.PROCESSED / "stops.parquet")
    pop = pd.read_parquet(config.PROCESSED / "population.parquet")
    return nodes, edges, stops, pop


def main() -> None:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    config.TABLES.mkdir(parents=True, exist_ok=True)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    nodes, edges, stops, pop = load()
    g = nw.graph(edges, pd.Index(nodes.id))
    nxy = ac.project(nodes.lon, nodes.lat)
    pxy = ac.project(pop.lon, pop.lat)
    layers = {"BRT station": stops[stops.brt], "Any Transjakarta stop": stops}
    node_d, node_s, home_d, crow_d = {}, {}, {}, {}
    for k, s in layers.items():
        sxy = ac.project(s.lon, s.lat)
        node_d[k], node_s[k] = ac.nearest_stop(g, nxy, sxy)
        home_d[k] = ac.home_walk(pop, nxy, node_d[k])
        crow_d[k] = cKDTree(sxy).query(pxy)[0]
    ok = np.isfinite(home_d["BRT station"])
    w = pop["pop"].to_numpy(float)

    # share of residents beyond each budget, by layer and walking speed
    rows = []
    for k in layers:
        for persona, v in config.SPEEDS.items():
            for b in range(1, 31):
                rows.append({"layer": k, "persona": persona, "minutes": b,
                             "share_within": 1 - ac.share_beyond(pop, home_d[k], b, v)})
    curve = pd.DataFrame(rows)
    curve.to_csv(config.TABLES / "share_within_minutes.csv", index=False)

    by_city = pd.DataFrame({
        "city": pop.city, "pop": w, "brt": home_d["BRT station"], "any": home_d["Any Transjakarta stop"]})
    city = by_city.groupby("city").apply(lambda d: pd.Series({
        "residents_m": d["pop"].sum() / 1e6,
        "beyond_10min_brt_pct": 100 * ac.share_beyond(d, d.brt, 10),
        "beyond_10min_any_pct": 100 * ac.share_beyond(d, d["any"], 10)}), include_groups=False).round(1)
    city.to_csv(config.TABLES / "by_city.csv")

    # detour: walking distance vs straight line to the nearest BRT station
    crow, walk = crow_d["BRT station"][ok], home_d["BRT station"][ok]
    detour = walk / np.maximum(crow, 1)
    far = crow > 200
    looks_close = (ac.minutes(crow) <= 10) & (ac.minutes(walk) > 10)
    wf = w[ok][far]
    order = np.argsort(detour[far])
    med = float(detour[far][order][np.searchsorted(np.cumsum(wf[order]), wf.sum() / 2)])     # resident-weighted
    m = {
        "data": {"overture_release": config.OVERTURE_RELEASE, "streets_km": round(edges.length_m.sum() / 1e3),
                 "street_nodes": len(nodes), "stops": len(stops), "brt_stops": int(stops.brt.sum()),
                 "brt_stations": int(stops[stops.brt].stop_name.nunique()),
                 "residents_m": round(w.sum() / 1e6, 2),
                 "residents_snapped_pct": round(100 * w[ok].sum() / w.sum(), 1)},
        "speed_mps": config.SPEEDS,
        "beyond_pct": {k: {p: {str(b): round(100 * ac.share_beyond(pop, home_d[k], b, v), 1)
                               for b in config.BUDGETS_MIN}
                           for p, v in config.SPEEDS.items()} for k in layers},
        "detour": {"median": round(med, 2),
                   "p90": round(float(np.percentile(detour[far], 90)), 2),
                   "looks_close_but_far_pct": round(100 * w[ok][looks_close].sum() / w[ok].sum(), 1)},
        "by_city": city.reset_index().to_dict(orient="records"),
    }
    (config.REPORTS / "metrics.json").write_text(json.dumps(m, indent=2))
    for k, tag in [("BRT station", "brt"), ("Any Transjakarta stop", "any")]:
        np.save(config.PROCESSED / f"node_walk_{tag}.npy", node_d[k].astype(np.float32))
        np.save(config.PROCESSED / f"node_stop_{tag}.npy", node_s[k].astype(np.int32))

    # ---- figures ----
    cities = gpd.read_file(config.PROCESSED / "cities.geojson")
    u, v = pd.Index(nodes.id).get_indexer(edges.u), pd.Index(nodes.id).get_indexer(edges.v)
    segs = np.stack([np.c_[nodes.lon.to_numpy()[u], nodes.lat.to_numpy()[u]],
                     np.c_[nodes.lon.to_numpy()[v], nodes.lat.to_numpy()[v]]], axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.2), facecolor="#0E1116")
    cmap = plt.get_cmap("magma_r")
    titles = ["Walk to the nearest BRT station", "Walk to the nearest Transjakarta stop of any kind"]
    for ax, k, title in zip(axes, layers, titles):
        mins = ac.minutes(np.minimum(node_d[k][u], node_d[k][v]))
        order = np.argsort(-mins)
        lc = LineCollection(segs[order], colors=cmap(np.clip(mins[order], 0, 30) / 30), linewidths=0.35)
        ax.add_collection(lc)
        cities.boundary.plot(ax=ax, color="#ffffff", lw=0.5, alpha=0.35)
        s = layers[k]
        if k == "BRT station":
            ax.scatter(s.lon, s.lat, s=2.5, color="#ffffff", zorder=3)
        ax.set_xlim(106.685, 106.975)
        ax.set_ylim(-6.375, -6.09)
        ax.set_aspect(1 / np.cos(np.radians(6.2)))
        ax.set_facecolor("#0E1116")
        ax.axis("off")
        ax.set_title(title, color="#ffffff", fontsize=14, loc="left")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 30))
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.03, pad=0.02, aspect=50)
    cb.set_label("minutes on foot at 1.25 m/s (30+ = 30)", color="#ffffff")
    cb.ax.tick_params(colors="#ffffff")
    fig.text(0.125, 0.03, "Streets: Overture Maps Foundation (OpenStreetMap and others). "
             "Stops: official Transjakarta GTFS, November 2026. Rail (KRL, MRT, LRT) not included.",
             color="#9aa4b2", fontsize=9)
    plt.savefig(config.FIGURES / "01_walk_maps.png", facecolor=fig.get_facecolor())
    plt.close()

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for k, col in zip(layers, [ORANGE, BLUE]):
        for p, ls in zip(config.SPEEDS, ["-", "--"]):
            c = curve[(curve.layer == k) & (curve.persona == p)]
            ax.plot(c.minutes, 100 * c.share_within, color=col, ls=ls, lw=2.2,
                    label=f"{k} · {p.lower()} ({config.SPEEDS[p]} m/s)")
    ax.axvline(10, color=GREY, lw=1)
    ax.set_xlabel("minutes on foot")
    ax.set_ylabel("residents who can reach it (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Most Jakartans live near a bus stop; few live near a BRT station", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    plt.savefig(config.FIGURES / "02_share_within.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.hist(np.clip(detour[far], 1, 4), bins=60, weights=w[ok][far] / 1e3, color=BLUE, edgecolor="white", linewidth=0.3)
    ax.axvline(med, color=ORANGE, lw=2)
    ax.text(med + 0.04, ax.get_ylim()[1] * 0.9, f"median {med:.2f}×", color=ORANGE)
    ax.set_xlabel("walking distance ÷ straight-line distance to the nearest BRT station (4+ = 4)")
    ax.set_ylabel("residents (thousands)")
    ax.set_title("The walk is usually half as long again as the map suggests", loc="left", fontweight="bold")
    plt.savefig(config.FIGURES / "03_detour.png")
    plt.close()
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
