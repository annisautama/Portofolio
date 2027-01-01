# Data

| File | Source | How to get it |
|---|---|---|
| `raw/segment.parquet`, `raw/connector.parquet`, `raw/division_area.parquet` | Overture Maps Foundation, release 2026-12-16.0, themes transportation and divisions (ODbL) | Read from `s3://overturemaps-us-west-2/release/2026-12-16.0/` (anonymous) with a bounding-box filter on 106.68, -6.38, 106.98, -6.08 |
| `raw/transjakarta_gtfs.zip` | Official Transjakarta GTFS feed, published November 2026 | https://gtfs.transjakarta.co.id/files/file_gtfs.zip |
| Population | High Resolution Settlement Layer, Meta and CIESIN (CC BY 4.0) | Read on the fly by `scripts/build_data.py` from `dataforgood-fb-data` on AWS Open Data |

`data/raw/` and the large network files (`processed/edges.parquet`, `processed/nodes.parquet`) are not committed;
`scripts/build_data.py` rebuilds them. Committed: `processed/stops.parquet` (stops with BRT flag and route types),
`processed/population.parquet` (30 m cells inside mainland Jakarta) and `processed/cities.geojson` (the five cities).

Rules applied:
- Road segments only; `motorway` (toll roads), segments that deny pedestrians, and private segments that allow no
  one are removed.
- Only the largest connected street network is kept.
- Stops served by at least one route, excluding the tourist loops (`Bus Wisata`). A stop is a BRT stop when a route
  with `route_desc = BRT` serves it.
- Population cells inside the five mainland cities (Kepulauan Seribu excluded).
