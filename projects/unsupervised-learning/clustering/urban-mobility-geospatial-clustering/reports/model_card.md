# Model Card: NYC Mobility Archetypes, Day-Ahead Demand Forecast, Where-to-Wait Rule and Pilot Design

Three models, each feeding the next: the archetypes describe the taxi market and are used as a feature and as a
reporting unit for the forecast; the forecast drives the where-to-wait rule.

## 1 · Taxi mobility archetypes

| Item | Value |
|---|---|
| Task | Unsupervised segmentation of NYC taxi zones by mobility behaviour |
| Algorithm | K-Means, k = 5, 50 initialisations, fixed seed |
| Inputs | 15 zone-level features in 4 groups (intensity, trip profile, time of day / week, connectivity) from all 2024 taxi trips that start or end in the zone |
| Preprocessing | Clip each feature to its 2024 1st-99th percentile, standardise |
| Excluded on purpose | Coordinates, borough, zone area: spatial structure is used to *validate*, not to fit |
| Selection rule | Most granular k with mean bootstrap ARI ≥ 0.75, 10th percentile ≥ 0.70, smallest segment ≥ 10 zones (fixed before profiling) |
| Artifact | `models/archetype_model.joblib` |

**Data.** NYC TLC yellow and green taxi trips, 2024: 41.8 M raw, 39.7 M after six quality rules (95.0 % kept). 226 of
261 zones with at least 5 trips a day are segmented; the other 35 (mostly Staten Island) are "not clustered".

| Check | Result |
|---|---|
| Silhouette / Davies-Bouldin | 0.283 / 1.425 (moderate structure; k = 2 scores higher but only splits Manhattan from the rest) |
| Bootstrap stability (200 resamples) | ARI mean 0.81, 10th percentile 0.72 |
| Independent fits on H1 vs H2 2024 | ARI 0.89 |
| Monthly scoring, 2024 | 94.2 % of zones keep their archetype (89.7-97.3 %) |
| Random seeds (10) / activity thresholds | ARI 0.89-1.00 / 0.90-0.94 |
| Dropping a feature group | ARI 0.63 (time of day) to 0.84 (intensity) |
| Spatial coherence | 74 % of neighbouring pairs share an archetype vs 22 % by chance (lift 3.4, p = 0.001) |
| Surrogate decision tree (depth 4) | 85 % cross-validated fidelity |
| DBSCAN / HDBSCAN | At most 2 dense groups, up to 60 % noise: no natural clusters beyond core vs periphery |

## 2 · Day-ahead ride-hailing demand forecast

| Item | Value |
|---|---|
| Task | Uber + Lyft requests per zone and hour for day D, issued at the end of day D-1 |
| Algorithm | One global LightGBM model, Poisson objective, 256 zones (at least 5 requests a day) |
| Features | Hour, day of week, US holidays and the day before; zone and archetype (categorical); requests 24, 48, 168 and 336 hours earlier; mean of the same hour over the last 4 weeks; yesterday's and last week's daily totals; zone-hour level from the training months only |
| Split | Train Jan-Aug 2024, early stopping Sep-Oct (2,226 rounds), **test Nov-Dec 2024**, used for no choice |
| Code | `src/forecasting.py`; a test checks that every feature uses only data known before day D |

| Test, Nov-Dec 2024 | Same hour last week | 4-week same-hour mean | LightGBM |
|---|---:|---:|---:|
| WAPE per zone and hour | 22.0 % | 18.3 % | **14.5 %** |
| WAPE, city total per hour | 12.1 % | 10.8 % | **7.4 %** |

By archetype 13.4-15.8 %. Holidays: Thanksgiving error −9 % (naive +18 %), the day after +3 % (naive +41 %); New
Year's Eve −29 %, the weakest day, because one year of training contains no earlier New Year's Eve. Most of the
model's gain comes from the 4-week same-hour mean (88.6 % of split gain) and the week-ago lag (8.2 %).

## 3 · Where-to-wait rule

| Item | Value |
|---|---|
| Task | After a drop-off, recommend staying or moving to one neighbouring zone |
| Score | Forecast requests ÷ (drop-offs at that hour over the last 4 weeks + 1) |
| Rule | Best of the current zone and its neighbours; move only if at least 25 % better (`MIN_GAIN`, fixed before scoring) |
| Code | `src/positioning.py`; published as `outputs/tables/where_to_wait.csv` and `app/driver_app.html` |

| Nov-Dec 2024, weighted by real drop-offs | Moves | Requests per free driver | Uber requests with driver > 8 min away |
|---|---:|---:|---:|
| Stay | 0 % | 1.00 | 9.2 % |
| Busiest neighbour | 74 % | 1.21 | 10.0 % |
| **Score, move only if +25 %** | **59 %** | **1.51** | **10.8 %** |
| Oracle | 88 % | 1.72 | 11.4 % |

The rule captures 71 % of the oracle's gain. The forecast score ranks zone-hours well against the realised ratio
(Spearman 0.72) but weakly against driver arrival times (0.11). These are one-driver numbers: every other driver is
assumed to stay.

## 4 · At scale and pilot design (simulation)

| Item | Value |
|---|---|
| Question | What happens when many drivers follow the rule, and which experiment can measure it? |
| Supply model | Freed drivers = drop-offs of the zone-hour; each waits in one zone for the hour and serves at most one request there; requests shared equally among waiting drivers. Outcome: utilisation = share of freed drivers who get a request |
| Capacity-aware rule | Same targets as section 3; each origin offers its forecast surplus, each target accepts at most its forecast gap (forecasts only) |
| Code | `src/experiment.py`, notebook 11 |

| Result (compliance 50 %) | Value |
|---|---|
| Utilisation with nobody moving | 86.3 % |
| Rule as written (59 % of freed drivers asked to move) | −13.4 % |
| Capacity-aware rule (3 % asked to move) | +1.4 % (global effect +0.0117) |
| Driver-level A/B estimate | +0.0071: understates the effect by 39 % |
| Switchback, each zone randomised | bias +14 % (spill-over) |
| Switchback, 24 regions × 2-hour blocks | bias +5 %; detectable effect 1.5 / 1.2 / 0.8 / 0.6 % of utilisation after 1 / 2 / 4 / 8 weeks |

The model has no carry-over between hours, cruising, prices or cancellations, and its only randomness is the
assignment: real variance is larger, so an A/A period sets the final pilot length.

## Intended use

- **In scope:** operations reporting and drift monitoring by archetype; day-ahead planning of driver incentives and
  shifts; a driver-side suggestion, capped per target, to be **tested in a switchback pilot**; teaching the method to fleets in other
  cities, including Indonesian ride-hailing and delivery operators, after refitting on their own data.
- **Out of scope:** statements about how residents travel in general; allocating transport investment between
  neighbourhoods; any automatic decision about an individual driver or rider; claims about driver earnings.

## Limitations

- **Coverage:** taxis are 15.8 % of taxi + Uber / Lyft trip-ends (under 2 % in outer-borough archetypes), so the
  archetypes describe the taxi market.
- **Continuum, not clusters:** boundary zones are mixed; k = 6 narrowly failed the stability rule.
- **Supply sensitivity:** in Q1 2025 one vendor's outer-borough pick-ups grew 4-6×, moving 40 % of airport-catchment
  zones a month (2024: 4 %); changes are split by vendor before being read as demand.
- **Served demand only:** trip records hold no cancelled or unserved requests, idle drivers or surge prices; the move
  rule is validated on proxies. Uncapped, it backfires when many drivers follow it (section 4).
- **One year of history:** rare days (New Year's Eve) are poorly covered.

## Monitoring and maintenance

- Monthly: score the new month with the archetype model, compare switch rates with the 2024 range, split by vendor;
  track forecast WAPE per archetype against the 14.5 % baseline.
- Yearly: refit the archetypes (re-run the selection rule, including k = 6) and the forecast on the latest 12 months.
- Before any rollout: an A/A period, then a switchback experiment (24 regions × 2-hour blocks, at least 4 weeks) measuring requests per online hour, pick-up times and empty kilometres.
- 24 `pytest` tests run in CI on every change (`.github/workflows/urban-mobility-clustering-tests.yml`).
