# Model Card: NYC Taxi Mobility Archetypes

## Model details

| Item | Value |
|---|---|
| Task | Unsupervised segmentation of NYC taxi zones by mobility behaviour |
| Algorithm | K-Means, k = 5, 50 initialisations, fixed seed |
| Inputs | 15 zone-level features in 4 groups (intensity, trip profile, time of day / week, connectivity), built from all trips that start or end in the zone in 2024 |
| Preprocessing | Clip each feature to its 2024 1st–99th percentile, standardise (z-scores) |
| Excluded on purpose | Coordinates, borough, zone area: spatial structure is used to *validate*, not to fit |
| Output | Archetype per zone (5 named segments), distance to the archetype centre |
| Naming | Rules on the centroid profile (`src/profiling.py`), assigned after clustering |
| Selection rule | Most granular k with mean bootstrap ARI ≥ 0.75, 10th percentile ≥ 0.70, smallest segment ≥ 10 zones (fixed before profiling) |
| Artifact | `models/archetype_model.joblib` (scikit-learn 1.9.1) |
| Author | Annisa Utama Berliana |

## Intended use

- **In scope:** taxi operations reporting, dispatch and airport supply planning by archetype and hour, monthly drift
  monitoring of the TLC taxi feed, choosing comparable zones for descriptive policy comparisons.
- **Out of scope:** statements about how residents of an area travel in general; allocating transport investment
  between neighbourhoods; any decision about individuals (the model never sees individuals).

## Data

NYC TLC yellow and green taxi trip records, Jan–Dec 2024: 41.8 M raw trips, 39.7 M after six data-quality rules
(95.0 % kept). 226 of 261 zones with at least 5 trips per day are segmented; the other 35 (mostly Staten Island) are
reported as "not clustered". Q1 2025 and one month of Uber / Lyft records are used for monitoring and
representativeness only.

## Evaluation

| Check | Result |
|---|---|
| Silhouette / Davies-Bouldin | 0.283 / 1.425 (moderate structure; k = 2 scores higher but only splits Manhattan from the rest) |
| Bootstrap stability (200 resamples) | ARI mean 0.81, 10th percentile 0.72 |
| Independent fits on H1 vs H2 2024 | ARI 0.89 |
| Monthly scoring, 2024 | 94.2 % of zones keep their archetype (range 89.7–97.3 %) |
| Random seeds (10) | ARI 0.89–1.00 |
| Activity threshold 2 / 10 / 20 trips per day | ARI 0.94 / 0.93 / 0.90 on shared zones |
| Dropping a feature group | ARI 0.63 (time of day) to 0.84 (intensity) |
| Spatial coherence | 74 % of neighbouring pairs share an archetype vs 22 % by chance (lift 3.4, p = 0.001) |
| Surrogate decision tree (depth 4) | 85 % cross-validated fidelity |
| Density-based alternative (DBSCAN / HDBSCAN) | At most 2 dense groups and up to 60 % noise: no natural clusters beyond core vs periphery |

## Limitations

- **Coverage bias:** taxis are 15.8 % of taxi + Uber / Lyft trip-ends (Oct 2024): 33.8 % in the Manhattan Core,
  0.9 % in Outer-Borough Residential, 1.7 % in Airport Catchment.
- **Continuum, not clusters:** boundary zones are mixed types; 4–9 % of zones in non-core archetypes switch in a given
  month.
- **Supply sensitivity:** in Q1 2025 one technology vendor's outer-borough pick-ups grew 4–6×, shifting airport-catchment
  zones toward the residential profile (40 % monthly switch rate vs 4 % in 2024).
- **Lens dependence:** the archetypes are defined by the 15 features; the time-of-day group has the largest influence.
- k = 6 (separating a Downtown nightlife district) narrowly failed the stability rule; it may be valid with more data.

## Monitoring and maintenance

- Monthly: score the new month, compare switch rates per archetype with the 2024 range, split changes by vendor and service.
- Yearly: refit on the latest 12 months, re-run the selection rule (including k = 6), re-check representativeness.
- `pytest` (13 tests) and CI on every change (`.github/workflows/urban-mobility-clustering-tests.yml`).
