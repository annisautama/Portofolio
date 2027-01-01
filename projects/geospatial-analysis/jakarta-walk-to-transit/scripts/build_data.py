"""Build the processed inputs from raw open data.

Raw inputs (data/raw, not committed; see data/README.md for how to fetch them):
  segment.parquet, connector.parquet, division_area.parquet  Overture Maps, release 2026-12-16.0, Jakarta bbox
  transjakarta_gtfs.zip                                       Official Transjakarta GTFS feed
Population is read directly from the High Resolution Settlement Layer on AWS Open Data.

Usage: python scripts/build_data.py
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
import shapely
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src import network as nw  # noqa: E402

RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
HRSL = "/vsicurl/https://dataforgood-fb-data.s3.amazonaws.com/hrsl-cogs/hrsl_general/hrsl_general-latest.vrt"
CITIES = ["Jakarta Pusat", "Jakarta Utara", "Jakarta Barat", "Jakarta Selatan", "Jakarta Timur"]


def boundaries() -> gpd.GeoDataFrame:
    d = pq.read_table(RAW / "division_area.parquet", columns=["names", "subtype", "country", "geometry"]).to_pandas()
    d["name"] = d["names"].apply(lambda n: n["primary"])
    d = d[(d.country == "ID") & (d.subtype == "county") & d.name.isin(CITIES)]
    g = gpd.GeoDataFrame(d[["name"]], geometry=shapely.from_wkb(d.geometry), crs=4326)
    g = g.dissolve("name").reset_index()
    g["geometry"] = g.geometry.intersection(shapely.box(*config.BBOX))   # mainland only
    return g


def network():
    seg = pq.read_table(RAW / "segment.parquet",
                        columns=["subtype", "class", "access_restrictions", "connectors", "geometry"]).to_pandas()
    seg = seg[seg.subtype == "road"].reset_index(drop=True)
    seg["geometry"] = shapely.from_wkb(seg.geometry)
    tr = Transformer.from_crs(4326, nw.UTM, always_xy=True)
    edges = nw.build_edges(seg, lambda g: shapely.transform(g, lambda xy: np.c_[tr.transform(xy[:, 0], xy[:, 1])]))
    con = pq.read_table(RAW / "connector.parquet", columns=["id", "geometry"]).to_pandas()
    pts = shapely.from_wkb(con.geometry)
    nodes = pd.DataFrame({"id": con["id"], "lon": shapely.get_x(pts), "lat": shapely.get_y(pts)})
    used = pd.Index(pd.unique(np.r_[edges.u.to_numpy(), edges.v.to_numpy()]))
    nodes = nodes[nodes.id.isin(used)].reset_index(drop=True)
    edges = edges[edges.u.isin(nodes.id) & edges.v.isin(nodes.id)].reset_index(drop=True)
    # keep the largest connected street network; small fragments are gaps in the map data, not islands
    _, lab = connected_components(nw.graph(edges, pd.Index(nodes.id)), directed=False)
    keep = nodes.id[lab == np.bincount(lab).argmax()]
    nodes = nodes[nodes.id.isin(keep)].reset_index(drop=True)
    edges = edges[edges.u.isin(keep) & edges.v.isin(keep)].reset_index(drop=True)
    return nodes, edges


def stops() -> pd.DataFrame:
    z = zipfile.ZipFile(RAW / "transjakarta_gtfs.zip")
    read = lambda f: pd.read_csv(io.BytesIO(z.read(f)), dtype=str)   # noqa: E731
    s, st, t, r = read("stops.txt"), read("stop_times.txt"), read("trips.txt"), read("routes.txt")
    served = st[["trip_id", "stop_id"]].drop_duplicates().merge(t[["trip_id", "route_id"]]) \
        .merge(r[["route_id", "route_desc"]])[["stop_id", "route_id", "route_desc"]].drop_duplicates()
    served = served[served.route_desc != "Bus Wisata"]    # tourist loops
    agg = served.groupby("stop_id").agg(brt=("route_desc", lambda x: "BRT" in set(x)),
                                        kinds=("route_desc", lambda x: ", ".join(sorted(set(x)))),
                                        routes=("route_id", "nunique")).reset_index()
    out = s[["stop_id", "stop_name", "stop_lat", "stop_lon"]].merge(agg)
    out["lat"], out["lon"] = out.stop_lat.astype(float), out.stop_lon.astype(float)
    x0, y0, x1, y1 = config.BBOX
    out = out[out.lon.between(x0, x1) & out.lat.between(y0, y1)].drop(columns=["stop_lat", "stop_lon"])
    out["rail"] = False
    return pd.concat([out, rail_stations()], ignore_index=True)


def rail_stations() -> pd.DataFrame:
    """KRL, MRT and LRT stations from the Overture base theme (OpenStreetMap railway stations)."""
    cols = ["subtype", "class", "names", "source_tags", "geometry"]
    t = pq.read_table(RAW / "infrastructure.parquet", columns=cols).to_pandas()
    t = t[(t.subtype == "transit") & t["class"].isin(["railway_station", "subway_station"])].copy()
    t["stop_name"] = t["names"].apply(lambda n: n["primary"] if n is not None else None)
    t["network"] = t.source_tags.apply(lambda d: dict(d).get("network") if d is not None else None)
    keep = t.network.isin(config.RAIL_NETWORKS) | t.stop_name.isin(config.RAIL_EXTRA_KRL)
    t = t[keep].copy()
    c = shapely.centroid(shapely.from_wkb(t.geometry))
    return pd.DataFrame({"stop_id": "rail-" + t.network.fillna("KAI") + "-" + t.stop_name, "stop_name": t.stop_name,
                         "brt": False, "kinds": t.network.replace({"KAI": "KAI Commuter"}), "routes": 0,
                         "lat": shapely.get_y(c), "lon": shapely.get_x(c), "rail": True})


def population(cities: gpd.GeoDataFrame) -> pd.DataFrame:
    with rasterio.Env(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(HRSL) as src:
            w = from_bounds(*config.BBOX, src.transform)
            a = src.read(1, window=w, boundless=True, fill_value=0)
            tf = src.window_transform(w)
    a = np.where(np.isfinite(a) & (a > 0), a, 0.0)
    rows = []
    for name, geom in zip(cities.name, cities.geometry):
        inside = geometry_mask([geom], out_shape=a.shape, transform=tf, invert=True)
        r, c = np.nonzero(inside & (a > 0))
        lon, lat = rasterio.transform.xy(tf, r, c)
        rows.append(pd.DataFrame({"city": name, "lon": lon, "lat": lat, "pop": a[r, c]}))
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cities = boundaries()
    cities.to_file(OUT / "cities.geojson", driver="GeoJSON")
    nodes, edges = network()
    nodes.to_parquet(OUT / "nodes.parquet", index=False)
    gpd.GeoDataFrame(edges, geometry="geometry", crs=4326).to_parquet(OUT / "edges.parquet", index=False)
    stops().to_parquet(OUT / "stops.parquet", index=False)
    population(cities).to_parquet(OUT / "population.parquet", index=False)
    print(f"{len(nodes):,} nodes, {len(edges):,} edges, {edges.length_m.sum() / 1e3:,.0f} km")


if __name__ == "__main__":
    main()
