"""Build the 'Walk to Transjakarta' web app: one offline HTML page with the street network embedded.

Usage: python app/build_app.py   (after scripts/build_data.py and scripts/analyse.py)
"""
from __future__ import annotations

import base64
import gzip
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import access as ac  # noqa: E402
from src import config  # noqa: E402
from src import network as nw  # noqa: E402

TEMPLATE, OUT = ROOT / "app" / "template.html", ROOT / "app" / "walk_to_transjakarta.html"
LON0, LAT0, Q = config.BBOX[0], config.BBOX[1], 1e5     # coordinates stored as 1e-5 degree steps from the corner


def network_blob(nodes: pd.DataFrame, edges: pd.DataFrame) -> str:
    g = nw.graph(edges, pd.Index(nodes.id)).tocsr()
    lon = np.round((nodes.lon.to_numpy() - LON0) * Q).astype(np.uint16)
    lat = np.round((nodes.lat.to_numpy() - LAT0) * Q).astype(np.uint16)
    w = np.minimum(np.round(g.data * 4), 65535).astype(np.uint16)            # quarter metres
    head = np.array([len(nodes), g.nnz], dtype=np.uint32)
    raw = b"".join([head.tobytes(), lon.tobytes(), lat.tobytes(), g.indptr.astype(np.uint32).tobytes(),
                    g.indices.astype(np.uint32).tobytes(), w.tobytes()])
    return base64.b64encode(gzip.compress(raw, 9)).decode()


def payload() -> dict:
    nodes = pd.read_parquet(config.PROCESSED / "nodes.parquet")
    edges = pd.read_parquet(config.PROCESSED / "edges.parquet", columns=["u", "v", "length_m"])
    stops = pd.read_parquet(config.PROCESSED / "stops.parquet")
    nxy = ac.project(nodes.lon, nodes.lat)
    idx, _ = ac.snap(ac.project(stops.lon, stops.lat), nxy)
    stops = stops.assign(node=idx)[idx >= 0]
    cities = gpd.read_file(config.PROCESSED / "cities.geojson").simplify(0.0005)
    rings = []
    for geom in cities.geometry:
        for poly in getattr(geom, "geoms", [geom]):
            rings.append([[round(x, 4), round(y, 4)] for x, y in poly.exterior.coords])
    m = json.loads((config.REPORTS / "metrics.json").read_text())
    return {
        "net": network_blob(nodes, edges),
        "origin": [LON0, LAT0, Q],
        "stops": {"name": stops.stop_name.tolist(), "lon": stops.lon.round(5).tolist(),
                  "lat": stops.lat.round(5).tolist(),
                  "node": stops.node.astype(int).tolist(), "brt": stops.brt.astype(int).tolist(),
                  "rail": stops.rail.astype(int).tolist(),
                  "kinds": stops.kinds.tolist()},
        "cities": rings, "speeds": config.SPEEDS, "metrics": m,
    }


def main() -> None:
    data = json.dumps(payload(), separators=(",", ":"))
    OUT.write_text(TEMPLATE.read_text().replace("__DATA__", data))
    print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
