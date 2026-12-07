# Data

| Folder | Content | In git |
|---|---|---|
| `raw/trips/` | Monthly TLC trip records (parquet): yellow + green Jan 2024 – Mar 2025, Uber/Lyft (FHVHV) Oct 2024 | No (~1.3 GB) |
| `raw/zones/` | Taxi zone shapefile and lookup as published by TLC | No |
| `zones/` | Simplified zone polygons (GeoJSON, WGS84), lookup table, zone adjacency (pairs of touching zones) | Yes |
| `processed/` | Zone-level aggregates built from the raw files by `src/preprocessing.py` | Yes (~10 MB) |

## Source

NYC Taxi & Limousine Commission, TLC Trip Record Data:
<https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>. Files are downloaded from the TLC distribution host by
`python -m src.data_loader`. The data remain subject to TLC's terms; TLC does not guarantee the accuracy or
completeness of the records submitted by technology providers.

## Processed tables

| Table | Grain | Columns |
|---|---|---|
| `zone_hour` | zone × role (pickup / dropoff) × service × month × weekend flag × hour | `trips` |
| `od_month` | origin zone × destination zone × service × month | `trips`, `distance`, `duration_min`, `fare`, `card_trips`, `card_tip`, `card_fare`, `cbd_fee_trips` |
| `daily` | service × date | `trips` |
| `zone_vendor` | pick-up zone × service × month × technology vendor | `trips` |
| `quality` | service × month | raw rows, rows removed per rule, clean rows |
| `fhvhv_zone` | zone (Oct 2024) | Uber / Lyft pick-ups and drop-offs |

No individual trip, timestamp or vehicle is stored: the smallest published cell is a zone-hour count over a month.

## Cleaning rules (applied in this order, every removal counted)

1. Pick-up outside the file's month
2. Unknown zone (264 "Unknown", 265 "Outside of NYC")
3. Duration below 1 minute or above 3 hours
4. Distance below 0.1 or above 100 miles
5. Average speed above 80 mph
6. Fare not positive (refunds, voided trips) or above $1,000

2024: 41.8 M raw trips → 39.7 M clean (95.0 % kept).
