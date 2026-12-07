"""Download the official NYC TLC trip records and taxi-zone boundaries."""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd

from src import config


def _download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    return dest


def trip_file(service: str, month: str) -> Path:
    return config.TRIPS_DIR / f"{service}_tripdata_{month}.parquet"


def download_trips(services=config.SERVICES, months=config.ALL_MONTHS, fhvhv_month=config.FHVHV_MONTH) -> list[Path]:
    """Download monthly trip files (skips files that already exist)."""
    files = []
    for month in months:
        for service in services:
            files.append(_download(f"{config.TLC_BASE_URL}/trip-data/{service}_tripdata_{month}.parquet",
                                   trip_file(service, month)))
    if fhvhv_month:
        files.append(_download(f"{config.TLC_BASE_URL}/trip-data/fhvhv_tripdata_{fhvhv_month}.parquet",
                               trip_file("fhvhv", fhvhv_month)))
    return files


def download_zones() -> None:
    _download(f"{config.TLC_BASE_URL}/misc/taxi_zone_lookup.csv", config.ZONES_RAW_DIR / "taxi_zone_lookup.csv")
    z = _download(f"{config.TLC_BASE_URL}/misc/taxi_zones.zip", config.ZONES_RAW_DIR / "taxi_zones.zip")
    with zipfile.ZipFile(z) as f:
        f.extractall(config.ZONES_RAW_DIR)


def build_zone_geometry(tolerance_ft: float = 60.0) -> gpd.GeoDataFrame:
    """Simplified taxi-zone polygons in WGS84, small enough to commit and to draw interactively."""
    shp = next(config.ZONES_RAW_DIR.rglob("taxi_zones.shp"))
    gdf = gpd.read_file(shp)[["LocationID", "zone", "borough", "geometry"]]
    gdf = gdf.dissolve(by="LocationID", as_index=False, aggfunc="first")   # zone 56 / 103 come in several parts
    gdf["area_km2"] = gdf.geometry.area * 0.3048 ** 2 / 1e6                # source CRS is EPSG:2263 (feet)
    gdf["geometry"] = gdf.geometry.simplify(tolerance_ft, preserve_topology=True)
    gdf = gdf.to_crs(4326)
    gdf["LocationID"] = gdf["LocationID"].astype(int)
    out = config.ZONES_DIR / "taxi_zones.geojson"
    out.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out, driver="GeoJSON")
    lookup = pd.read_csv(config.ZONES_RAW_DIR / "taxi_zone_lookup.csv")
    lookup.to_csv(config.ZONES_DIR / "taxi_zone_lookup.csv", index=False)
    return gdf


def build_adjacency(buffer_ft: float = 100.0) -> pd.DataFrame:
    """Pairs of zones whose (full-resolution) boundaries touch or lie within ``buffer_ft`` of each other."""
    shp = next(config.ZONES_RAW_DIR.rglob("taxi_zones.shp"))
    gdf = gpd.read_file(shp)[["LocationID", "geometry"]].dissolve(by="LocationID", as_index=False)
    buf = gdf.assign(geometry=gdf.geometry.buffer(buffer_ft))
    pairs = gpd.sjoin(buf, buf, predicate="intersects")
    pairs = pairs[pairs["LocationID_left"] < pairs["LocationID_right"]]
    adj = pairs[["LocationID_left", "LocationID_right"]].rename(
        columns={"LocationID_left": "zone_a", "LocationID_right": "zone_b"}).astype(int).sort_values(["zone_a", "zone_b"])
    adj.to_csv(config.ZONES_DIR / "zone_adjacency.csv", index=False)
    return adj


def load_adjacency() -> pd.DataFrame:
    return pd.read_csv(config.ZONES_DIR / "zone_adjacency.csv")


def load_zones() -> gpd.GeoDataFrame:
    gdf = gpd.read_file(config.ZONES_DIR / "taxi_zones.geojson")
    gdf["LocationID"] = gdf["LocationID"].astype(int)
    return gdf


def load_lookup() -> pd.DataFrame:
    return pd.read_csv(config.ZONES_DIR / "taxi_zone_lookup.csv")


def main() -> None:
    download_zones()
    build_zone_geometry()
    build_adjacency()
    download_trips()


if __name__ == "__main__":
    main()
