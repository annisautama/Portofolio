# 🚕 Urban Mobility Geospatial Clustering

### Discovering Mobility Hubs and Travel Patterns from NYC Taxi Trips

An end-to-end unsupervised machine learning project that uses geospatial clustering to discover hidden urban mobility
patterns across New York City.

The project turns **39.7 million real taxi trips** (NYC TLC, 2024) into **five interpretable mobility archetypes** of
taxi zones using spatial feature engineering, a comparison of partitioning and density-based clustering, multi-angle
cluster validation and interactive geospatial visualisation, and then uses those archetypes for fleet, airport,
monitoring and policy questions.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Clustering-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![GeoPandas](https://img.shields.io/badge/GeoPandas-Geospatial-139C5A?style=for-the-badge)
![Folium](https://img.shields.io/badge/Folium-Interactive_Maps-77B829?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-13_passing-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

<p align="center"><img src="outputs/figures/19_archetype_map.png" width="70%"></p>

---

## ⚡ Key Results

| Result | Value |
|---|---|
| Data | **41.8 M** yellow + green taxi trips in 2024 → **39.7 M** after 6 quality rules (95.0 % kept) |
| Segmentation | **5 archetypes** for 226 taxi zones (K-Means, 15 behavioural features, no coordinates) |
| Stability | Bootstrap ARI **0.81**; fitted separately on H1 and H2 2024: ARI **0.89**; **94 %** of zones keep their archetype month to month |
| Spatial coherence | Neighbouring zones share an archetype **3.4×** more often than chance, although location was never an input |
| Explainability | A 4-level decision tree on raw features reproduces **85 %** of assignments |
| Market structure | Manhattan Core = **84 %** of taxi trips; taxis capture **34 %** of ride-hail trips there but **< 2 %** in outer-borough archetypes |
| Monitoring (Q1 2025) | Re-scoring flagged a **supply change**: one vendor's outer-borough pick-ups grew **4–6×**, moving 40 % of airport-catchment zones per month |
| Policy (congestion pricing) | Like-for-like core zones: taxi pick-ups **+11.0 %** inside the charging zone vs **+6.4 %** outside: no sign of a drop |

Every number comes from the executed notebooks and [`reports/final_metrics.json`](reports/final_metrics.json).

📊 Executive presentation: [slides (PDF)](reports/executive_summary_deck.pdf) · [PowerPoint (.pptx)](reports/executive_summary_deck.pptx)

📄 Business report: [Executive Summary](reports/executive_summary.md) · [Model Card](reports/model_card.md)

🗺️ Interactive map: [`outputs/maps/mobility_archetypes.html`](outputs/maps/mobility_archetypes.html) (download and open in a browser)

---

## 🧭 Seven decisions that shaped this project

| # | Decision | Evidence |
|---|---|---|
| 1 | **Real public data, aggregated to zones** | 41.8 M official TLC records; nothing below a zone-hour-month count is stored, so no individual can be traced |
| 2 | **Behaviour features only, no coordinates** | Spatial coherence becomes a *test* the model can fail, instead of something it was given (it passed: lift 3.4, p = 0.001) |
| 3 | **Selection rule fixed before looking at segments** | "Most detailed k that is reproducible" chose k = 5; silhouette alone would have chosen k = 2 (Manhattan vs the rest) |
| 4 | **Test whether natural clusters exist at all** | DBSCAN / HDBSCAN find at most 2 dense groups with up to 60 % noise → segments of a continuum, reported with each zone's distance |
| 5 | **Measure who the data represents** | Taxis are 15.8 % of taxi + Uber/Lyft trips; under 2 % in outer-borough archetypes → archetypes are valid for the taxi market only |
| 6 | **Check data supply before interpreting change** | The Q1 2025 jump outside Manhattan came mostly from one technology vendor (+291 % to +522 %), not only from demand |
| 7 | **Use archetypes for fair comparisons, without causal claims** | Congestion pricing compared within the Manhattan Core archetype; stated as descriptive, with a path to a causal design |

---

## 🎯 Project Overview

Urban transportation systems generate enormous amounts of spatial and temporal data.

However, raw trip records do not directly tell us:

- Which areas behave as major mobility hubs?
- Which neighborhoods have similar mobility patterns?
- Where do airport-oriented trips concentrate?
- Which areas are highly active during commuting hours?
- Which locations behave differently from surrounding areas?
- How do mobility patterns change between weekdays and weekends?

This project addresses these questions using unsupervised learning and geospatial analytics.

Instead of clustering individual passengers, we cluster **taxi zones** based on their mobility behavior.

The result is a geographic segmentation of NYC into interpretable mobility archetypes.

---

## 🔎 Research Question

**Can unsupervised machine learning identify meaningful urban mobility archetypes from taxi trip activity?**

**Yes, with an important qualification.** Five archetypes are reproducible, explainable and geographically coherent,
but they are segments of a **continuum** rather than sharply separated groups, and they describe the **taxi** market,
not all mobility.

| Supporting question | Answer |
|---|---|
| Which taxi zones act as major mobility hubs? | 45 Manhattan Core zones (84 % of trips), plus 28 Gateways & Pick-up Hubs: JFK, LaGuardia, Financial District, Downtown Brooklyn, Jamaica |
| Which zones have similar temporal and trip characteristics? | Five archetypes (table below), defined mostly by time-of-day profile and connectivity |
| Can density-based clustering discover spatially concentrated patterns? | Only the core / periphery split; most of the city is a transition belt that DBSCAN / HDBSCAN label as noise |
| How stable are the discovered clusters? | Bootstrap ARI 0.81, H1 vs H2 ARI 0.89, 94 % monthly consistency, seed and threshold robust |
| What distinguishes one archetype from another? | See the signature heatmap and the surrogate rules (trip distance, tips, airport share, evening pick-ups) |

---

## 🧠 Analytical Approach

```text
NYC TLC Trip Records (yellow + green 2024, Q1 2025; Uber/Lyft Oct 2024)
        │
        ▼
Data Quality & Cleaning ............ 6 rules, every removal counted per month (95.0 % kept)
        │
        ▼
Taxi Zone Aggregation .............. zone × hour, origin–destination × month, vendor (≈10 MB, committed)
        │
        ▼
Spatial + Temporal Feature Engineering (15 features, NO coordinates)
        │
        ├── Intensity ............... trips per day (log), net inflow
        ├── Trip profile ............ distance, speed, tip %
        ├── Time of day / week ...... AM / PM peak pick-up and drop-off shares, night share, weekend ratio
        └── Connectivity ............ airport share, Manhattan share, intra-borough share, destination entropy
        │
        ▼
Feature Scaling .................... clip to 1st–99th percentile, standardise
        │
        ▼
Dimensionality Reduction ........... PCA (for visualisation and interpretation)
        │
        ▼
Multiple Clustering Algorithms
        │
        ├── K-Means ✅
        ├── Ward agglomerative · Gaussian mixture · Spatially constrained Ward
        ├── DBSCAN
        └── HDBSCAN
        │
        ▼
Cluster Validation
        │
        ├── Silhouette Score · Davies-Bouldin Index
        ├── Cluster Stability (bootstrap, H1 vs H2, monthly, seeds, thresholds, feature groups)
        └── Spatial Interpretability (join-count test against a permutation null)
        │
        ▼
Cluster Profiling .................. signatures, hourly curves, surrogate decision tree
        │
        ▼
Mobility Archetypes (5)
        │
        ▼
Interactive Geospatial Visualization + Insights (fleet, network, representativeness, monitoring, policy)
```

---

## 🗺️ Dataset

This project uses the official **NYC Taxi & Limousine Commission (TLC) Trip Record Data**.

| Data | Period | Rows | Use |
|---|---|---:|---|
| Yellow taxi trips | Jan 2024 – Mar 2025 | 52.4 M | Features, clustering, monitoring |
| Green taxi trips | Jan 2024 – Mar 2025 | 0.8 M | Features, clustering, monitoring |
| High-volume for-hire (Uber / Lyft) | Oct 2024 | 20.0 M | Representativeness check only |
| Taxi zone boundaries + lookup | – | 263 zones | Maps, adjacency, boroughs |

The TLC trip records contain fields such as:

- pickup/drop-off date and time
- pickup/drop-off taxi zone
- trip distance
- passenger count
- fare information, tips
- payment type, rate type
- technology vendor, congestion fee (2025)

Source: [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).

The analysis uses taxi-zone-level aggregates rather than attempting to expose individual passenger behavior.

### Data quality

<p align="center"><img src="outputs/figures/02_data_quality.png" width="70%"></p>

| Rule | Removed (2024) |
|---|---:|
| Fare ≤ 0 (refunds, voids) or > $1,000 | 1.52 % |
| Distance < 0.1 or > 100 mi | 1.24 % |
| Duration < 1 min or > 3 h | 1.21 % |
| Unknown zone (264 / 265) | 1.04 % |
| Speed > 80 mph, pick-up outside the file month | < 0.01 % |

### Representativeness: taxis are not "mobility"

<p align="center"><img src="outputs/figures/06_taxi_share_vs_uber_lyft.png" width="55%"></p>

In October 2024 taxis carried **15.8 %** of taxi + Uber / Lyft trip-ends: 30.5 % in Manhattan, 5.9 % in Queens,
2.1 % in Brooklyn, 0.7 % in the Bronx. This is the main limitation of every conclusion below, and it is measured,
not assumed.

---

## 📊 Unit of Analysis

The primary unit of analysis is:

```text
Taxi Zone (profile over 2024)
```

rather than individual taxi trips. Each trip counts for both of its ends: as a pick-up in its origin zone and as a
drop-off in its destination zone. For monitoring, the same features are recomputed per **Taxi Zone × Month**.

Taxi activity is extremely concentrated: the top 10 % of zones hold **68 %** of trips, and the median zone has 48 trips
a day. Zones with **fewer than 5 trips per day** (35 zones, 0.03 % of trips, mostly Staten Island) are not clustered:
their shares would be noise. They appear in grey on every map.

<p align="center"><img src="outputs/figures/05_activity_concentration.png" width="85%"></p>

Example:

```text
JFK Airport (zone 132)
├── daily_trips            5,906
├── net_inflow             −0.63   (more pick-ups than drop-offs)
├── avg_trip_distance      16.1 mi
├── pm_peak_pickup_share   21 %
├── airport_share          3 %     (other end is an airport)
├── manhattan_share        62 %
└── destination_diversity  0.85    (the most diverse in the city)
```

---

## 🧩 Feature Engineering

The project creates four groups of features. **Coordinates, borough and zone size are deliberately excluded.**

**1. Mobility Intensity:** `log_daily_trips`, `net_inflow` (drop-offs vs pick-ups)

**2. Trip Characteristics:** `avg_distance_mi`, `avg_speed_mph`, `tip_pct` (card trips)

**3. Temporal Behavior:** `am_peak_pickup_share`, `am_peak_dropoff_share`, `pm_peak_pickup_share`,
`pm_peak_dropoff_share` (weekdays 7–10 h and 16–19 h), `night_share` (22–5 h), `weekend_ratio`

**4. Spatial Connectivity and Airport Mobility:** `airport_share` (other end is JFK, LaGuardia or Newark, taken from
taxi-zone ids, not coordinates), `manhattan_share`, `intra_borough_share`, `destination_diversity` (normalised
entropy)

<p align="center"><img src="outputs/figures/07_feature_maps.png" width="95%"></p>

No feature contains location, yet every feature has a clear geography. The strongest correlation (airport share vs
Manhattan share, ρ = −0.90) is kept because the two diverge exactly where it matters (the airports and Manhattan
zones). PCA: the first component (42 %) is the core-vs-periphery axis, the second (17 %) separates night / weekend
destinations from weekday-morning workplaces.

---

## 🤖 Clustering Strategy

Five algorithm families were compared on the same standardised features, for k = 2 … 10:

| Algorithm | Role | Outcome |
|---|---|---|
| **K-Means** | Centroid baseline, can score new months by nearest centroid | ✅ Most reproducible at almost every k |
| Ward agglomerative | Hierarchical alternative | Bootstrap ARI 0.5–0.6 for k ≥ 3: unstable |
| Gaussian mixture | Elliptical clusters | Stable only at k = 2 and 4 |
| Spatially constrained Ward | Forces contiguous districts | Slightly more coherent (lift 3.7 vs 3.4) but worse separation (DB 1.80 vs 1.42) |
| **DBSCAN / HDBSCAN** | Tests for natural dense groups | At most 2 groups, up to 60 % noise |

<p align="center"><img src="outputs/figures/10_model_selection.png" width="100%"></p>

**Selection rule (written in `src/pipeline.py` before profiling):** mean bootstrap ARI ≥ 0.75 and its 10th percentile
≥ 0.70, at least 3 segments, none below 10 zones, no noise → take the largest k.

| K-Means | k = 2 | k = 4 | **k = 5** ✅ | k = 6 | k = 7 |
|---|---:|---:|---:|---:|---:|
| Silhouette | 0.347 | 0.297 | **0.283** | 0.273 | 0.266 |
| Bootstrap ARI (mean) | 0.956 | 0.887 | **0.811** | 0.802 | 0.738 |
| Bootstrap ARI (p10) | 0.910 | 0.826 | **0.703** | 0.699 ❌ | 0.625 ❌ |
| Smallest segment | 68 | 38 | **28** | 12 | 13 |

k = 6 would split a **Downtown nightlife district** (Villages, Lower East Side, SoHo, Hell's Kitchen) out of the core.
It missed the reproducibility rule by 0.001 and is kept as the candidate for the next review, not shipped.

<p align="center">
<img src="outputs/figures/11_density_methods.png" width="80%">
</p>

The goal is not to maximize a single metric blindly. A useful clustering solution should be statistically
reasonable, spatially coherent, stable, interpretable and useful for downstream mobility analysis.

---

## 📐 Cluster Validation

| Question | Test | Result |
|---|---|---|
| Survives small changes in the data? | 200 bootstrap resamples of zones | ARI mean **0.81** (p10 0.72) |
| Survives changes in time? | Independent fits on Jan–Jun and Jul–Dec | ARI **0.89** |
| | Each 2024 month scored with the annual model | **94.2 %** of zones keep their archetype (89.7–97.3 %) |
| Survives design choices? | 10 random seeds | ARI 0.89–1.00 |
| | Activity threshold 2 / 10 / 20 trips per day | ARI 0.94 / 0.93 / 0.90 |
| | Drop one feature group | ARI 0.63 (time of day) – 0.84 (intensity) |
| Meaningful in space? | Same-archetype neighbours vs 999 random relabellings | **74 %** vs 22 %, lift **3.4**, p = 0.001 |

<p align="center"><img src="outputs/figures/15_spatial_coherence.png" width="90%"></p>

**Silhouette Score** (0.283) and **Davies-Bouldin Index** (1.425) indicate moderate structure: consistent with the
density analysis, these are segments of a continuum. **Spatial interpretability** is the strongest evidence: a model
that never saw a map drew recognisable parts of the city.

<p align="center"><img src="outputs/figures/13_stability.png" width="95%"></p>

---

## 🗺️ Mobility Archetypes

The final names were assigned only after examining the actual cluster profiles (rules on the centroid, then checked
against hourly curves that were not used for naming).

| Archetype | Zones | Taxi trips | Signature | Typical zones |
|---|---:|---:|---|---|
| 🟦 **Manhattan Core** | 45 | 83.9 % | Very high volume, 2.6 mi trips, 23 % tips, 94 % of trips stay in Manhattan | Upper East Side, Midtown, Times Sq, Chelsea, Villages |
| 🟧 **Gateways & Pick-up Hubs** | 28 | 9.5 % | Trips start here; evening-rush pick-ups high, morning pick-ups low | JFK, LaGuardia, Financial District, Downtown Brooklyn, Jamaica |
| 🟪 **Inner-Ring Neighbourhoods** | 46 | 4.8 % | Net arrivals; night share 32 %, weekends 25 % busier than weekdays | Lower East Side, Williamsburg, Astoria, Park Slope, LIC |
| 🟩 **Outer-Borough Residential** | 70 | 1.2 % | Morning departures (29 % of weekday pick-ups 7–10 h), 9.8 mi trips, 7 % recorded tips | Flatbush, East New York, Canarsie, Bronx Concourse |
| 🟥 **Airport Catchment** | 37 | 0.6 % | 46 % of trips to / from an airport, low destination diversity | South Ozone Park, Jamaica Hills, Rosedale, Flushing |

These are analytical labels, not predefined classes.

<p align="center"><img src="outputs/figures/16_archetype_signatures.png" width="95%"></p>

<p align="center"><img src="outputs/figures/17_hourly_profiles.png" width="95%"></p>

### Explainable membership

A depth-4 decision tree on the raw features reproduces **85 %** of assignments (cross-validated): trips shorter than
3.7 miles → Manhattan Core; longer trips with tips under 12 % → outer-borough residential, or airport catchment when
destinations are concentrated; higher-tip zones split by airport share and by evening pick-ups (gateways vs inner ring).

---

## 📈 Example Output

### Mobility Cluster Map

<p align="center"><img src="outputs/figures/19_archetype_map.png" width="75%"></p>

Each color represents a discovered mobility archetype; grey zones have too little taxi activity to profile. The
**interactive** version (hover for zone facts) is [`outputs/maps/mobility_archetypes.html`](outputs/maps/mobility_archetypes.html)
and is also embedded in the Streamlit app.

### Archetypes in PCA space

<p align="center"><img src="outputs/figures/12_pca_archetypes.png" width="70%"></p>

---

## 💡 Business / Urban Analytics Questions

The resulting clusters were used to answer:

**Where are the highest-intensity mobility hubs, and when?** The core is 85 % of weekday pick-ups at every hour, but the
gateway share swings from 8 % (8:00) to 19 % (midnight). Dispatch guidance can be a 5 archetypes × 24 hours table
instead of 263 zones.

<p align="center"><img src="outputs/figures/20_demand_by_hour.png" width="95%"></p>

**How are the archetypes connected?** Two networks share one fleet: radial (88 % of core trips stay in the core; more than
half of gateway and inner-ring trips go into it) and local (43 % of outer-borough residential trips stay in that
archetype).

<p align="center"><img src="outputs/figures/21_od_flows.png" width="55%"></p>

**Which zones have strong commuting patterns?** Outer-borough residential zones send people out in the morning; gateways
and the core pick them up in the evening rush.

**Which zones exhibit unusual night-time activity?** The inner ring: Williamsburg, Bushwick and the Lower East Side have
the highest night shares in the city.

**Which zones are strongly connected to airport activity?** The airport catchment of south-east Queens (46 % of trips),
while the airports themselves behave like office districts.

**For which areas is taxi data a valid view of mobility?** Only the core (34 % of ride-hail trips) and, partly, the
gateways (11 %).

<p align="center"><img src="outputs/figures/22_representativeness.png" width="60%"></p>

**What changed in 2025?** Monthly re-scoring is a drift monitor. In Q1 2025, 40 % of airport-catchment zones switched
archetype each month (2024: 4 %). The cause was found in the data supply: vendor 2's pick-ups outside the core grew
+291 % to +522 %, vendor 1's +50 % to +67 %. Rule adopted: split any change by vendor and service before interpreting it.

<p align="center"><img src="outputs/figures/23_monitoring_2025.png" width="95%"></p>

**Did congestion pricing reduce taxi trips?** The charging zone (37 zones) was identified from the 2025 fee flag itself.
Comparing like with like inside the Manhattan Core archetype, pick-ups grew **+11.0 %** inside vs **+6.4 %** outside
(vendor 1: −1.6 pp, vendor 2: +6.4 pp). Conclusion: no sign of a drop; not a causal estimate.

<p align="center"><img src="outputs/figures/24_congestion_pricing.png" width="60%"></p>

The model is therefore treated as an exploratory decision-support tool, not as a system that automatically determines
transportation policy.

---

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| Data | Python, Pandas, NumPy, PyArrow, NYC TLC Trip Records |
| Machine Learning | Scikit-learn (K-Means, Agglomerative, GaussianMixture, DBSCAN, HDBSCAN, PCA, decision tree), SciPy |
| Geospatial | GeoPandas, Shapely, Folium |
| Visualization | Matplotlib, Folium |
| Deployment | Streamlit, Docker |
| Engineering | pytest, GitHub Actions, nbconvert (executed notebooks) |

---

## 📁 Project Structure

```text
urban-mobility-geospatial-clustering/
│
├── README.md
├── requirements.txt              # full environment (notebooks + tests)
├── requirements-app.txt          # app / model runtime
├── setup.py · pytest.ini
├── Dockerfile · docker-compose.yml
│
├── data/
│   ├── README.md                 # sources, tables, cleaning rules
│   ├── raw/                      # TLC downloads (not in git, ~1.3 GB)
│   ├── zones/                    # zone polygons (GeoJSON), lookup, adjacency
│   └── processed/                # zone-level aggregates (≈10 MB)
│
├── notebooks/
│   ├── 01_data_acquisition.ipynb
│   ├── 02_data_cleaning_eda.ipynb
│   ├── 03_spatial_feature_engineering.ipynb
│   ├── 04_geospatial_clustering.ipynb
│   ├── 05_cluster_validation.ipynb
│   ├── 06_cluster_profiling.ipynb
│   └── 07_mobility_insights.ipynb
│
├── src/
│   ├── config.py                 # paths, periods, cleaning thresholds, time windows
│   ├── data_loader.py            # download TLC files, zone geometry, adjacency
│   ├── preprocessing.py          # cleaning rules + aggregation
│   ├── features.py               # 15 zone features
│   ├── clustering.py             # preprocessing, algorithms, metrics, ArchetypeModel
│   ├── validation.py             # bootstrap stability, temporal agreement, join-count test
│   ├── profiling.py              # archetype naming, descriptions, surrogate tree
│   ├── pipeline.py               # model comparison, selection rule, final fit
│   ├── monitoring.py             # monthly re-scoring and drift flags
│   └── visualization.py          # style, static maps, Folium map
│
├── models/archetype_model.joblib
│
├── outputs/
│   ├── figures/                  # 24 figures used in this README
│   ├── maps/mobility_archetypes.html
│   └── tables/                   # features, model comparison, profiles, assignments, validation
│
├── reports/
│   ├── executive_summary.md · model_card.md · final_metrics.json
│   └── executive_summary_deck.pptx / .pdf
│
├── app/streamlit_app.py
└── tests/                        # data rules, features, model and selection rule
```

---

## 🚀 How to Run

Clone the repository:

```bash
git clone https://github.com/annisautama/Portofolio.git
```

```bash
cd Portofolio/projects/unsupervised-learning/clustering/urban-mobility-geospatial-clustering
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it.

macOS/Linux:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The aggregate tables are committed, so notebooks 03–07, the tests and the app run immediately. To rebuild everything
from the raw TLC files (~1.3 GB download):

```bash
python -m src.data_loader
```

```bash
python -m src.preprocessing
```

```bash
python -m src.pipeline
```

Then run the notebooks sequentially:

```text
01_data_acquisition
        ↓
02_data_cleaning_eda
        ↓
03_spatial_feature_engineering
        ↓
04_geospatial_clustering
        ↓
05_cluster_validation
        ↓
06_cluster_profiling
        ↓
07_mobility_insights
```

Run the dashboard:

```bash
streamlit run app/streamlit_app.py
```

Tests:

```bash
pytest -q
```

Docker:

```bash
docker compose up --build
```

---

## 📌 Reproducibility

The project separates raw data, processed data, feature engineering, modeling and visualization.

- Raw TLC files are not committed to GitHub because of their size; `src/data_loader.py` downloads them from the
  official source.
- Aggregates in `data/processed/` are committed so that the analysis reruns in seconds.
- All randomness is seeded (`config.RANDOM_STATE = 42`); the selection rule and naming rules are code, not judgement
  calls made after the fact.
- Notebooks are executed end-to-end; every number in this README and the reports comes from their outputs.
- 13 `pytest` tests (cleaning rules, feature validity, no location features, clipping, selection rule, saved model
  reproduces the published archetypes) run in CI.

---

## ⚠️ Data Limitations

TLC notes that the trip records are submitted by technology providers / bases and that TLC does not guarantee the
accuracy or completeness of every record.

Therefore:

- results should be interpreted as patterns in the published trip records
- clusters should not be treated as exact representations of all NYC mobility: **taxis are 15.8 % of taxi + Uber /
  Lyft trips**, and under 2 % in the outer-borough archetypes
- taxi activity is not equivalent to total transportation activity (subway, bus, walking and cycling are absent)
- spatial clusters depend on the selected period and feature definitions (time-of-day features matter most)
- changes in data supply (new vendors, dispatch channels) can look like changes in behaviour, as in Q1 2025
- the congestion-pricing comparison is descriptive (one quarter, no pre-trend test), not a causal estimate

---

## 🎯 What This Project Demonstrates

- Python, SQL-style aggregation logic and large-scale data processing (53 M trip records, 1.3 GB, aggregated in ~25 s)
- data cleaning with auditable rules
- feature engineering that separates behaviour from location
- unsupervised learning: K-Means, Ward, Gaussian mixtures, DBSCAN, HDBSCAN, spatially constrained clustering
- dimensionality reduction (PCA) for interpretation
- cluster validation beyond one metric: bootstrap, temporal, sensitivity and spatial permutation tests
- explainability of clusters with a surrogate decision tree
- geospatial analytics and interactive visualization
- monitoring and data-drift diagnosis
- careful policy analysis without overclaiming causality
- reproducible ML workflows (tests, CI, Docker)
- communicating ML results to non-technical stakeholders (executive summary, model card, slide deck)

---

## 👤 Author

**Annisa Utama Berliana**

Data Scientist / Machine Learning Enthusiast

Focus areas:

`Machine Learning` · `Geospatial Analytics` · `Unsupervised Learning` · `Data Products` · `Python`

---

## 📜 License

This project is provided for educational and portfolio purposes.

The underlying trip data remains subject to the terms and policies of the NYC Taxi & Limousine Commission.
