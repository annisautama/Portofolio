# Where Should a Ride-Hailing Driver Wait?

### Demand forecasting and driver positioning on 269 million New York trips, built to be refitted on Indonesian cities.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Clustering-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Demand_Forecast-2E7D32?style=for-the-badge)
![GeoPandas](https://img.shields.io/badge/GeoPandas-Geospatial-139C5A?style=for-the-badge)
[![Tests](https://img.shields.io/github/actions/workflow/status/annisautama/Portofolio/urban-mobility-clustering-tests.yml?branch=main&style=for-the-badge&logo=pytest&logoColor=white&label=Tests)](https://github.com/annisautama/Portofolio/actions/workflows/urban-mobility-clustering-tests.yml)
<p align="center"><img src="outputs/figures/00_overview.png" width="100%"></p>

## In one minute

- **The question.** An online driver drops a passenger and the app goes quiet. Wait here, or ride one area over?
  Thousands of drivers answer it every hour, mostly on instinct.
- **Why New York data.** No Indonesian platform publishes its trips. New York publishes every Uber and Lyft trip, 229
  million of them in 2024: the largest public ride-hailing dataset there is. The city is different; the driver's
  problem is the same.
- **What works.** Forecast tomorrow's requests per area and hour, divide by the drivers who usually become free there,
  and suggest one area over only when it is clearly better. For one driver who follows it: **+51 %** requests,
  tested on two months the model never saw. "Go where it is busy" gives only +21 %.
- **What changes at scale.** If half of all drivers follow the same suggestion they crowd the same zones and
  utilisation falls 13 %. Capped so each zone receives only the drivers it lacks: about **+1.4 %** for the whole fleet
  (simulation). Measuring it needs a switchback test (areas switched on and off in 2-hour blocks), not a
  driver A/B test.
- **For an Indonesian operator.** The method transfers; the numbers must be refitted on local trips:

| Same in Jakarta | Different in Jakarta, refit needed |
|---|---|
| Drivers wait where the last trip ended | Motorbikes as well as cars; food and parcels from the same driver pool |
| Demand is predictable by area, hour and day | Rain, Ramadan and payday cycles shift demand |
| Shortages sit one area away from the crowd | Odd-even plate rules; hexagon grid instead of taxi zones |
| Moves must be capped and tested by area and time | Fares regulated by band, so positioning matters even more |

## The problem

After every drop-off a ride-hailing driver decides alone where to wait. Most stay where the trip ended. But the zone
with the most requests is often also the zone where many other drivers have just finished a trip, and the zone that is
short of drivers is often one street over. The cost shows up as idle drivers, riders waiting for a car coming from far
away, and incentives paid in the wrong places.

Where fares can move only inside regulated bands, as for Indonesian ride-hailing, price cannot fix this. **Where drivers
wait** is the lever that remains. An operator needs three answers:

1. **How many requests will each area get tomorrow, hour by hour?** Incentives and shifts are planned the day before.
2. **Where and when are drivers missing?**
3. **Where should a free driver wait, without empty kilometres?**

No Indonesian operator publishes its trips, but New York publishes every taxi, Uber and Lyft trip. This project answers
the three questions on **229 million Uber and Lyft trips** and **39.7 million taxi trips** from 2024, with test months
the models never saw, and states which parts transfer to Jakarta, Surabaya or Bandung and which must be refitted
([evidence map](#what-is-measured-and-what-is-assumed)).

<p align="center"><img src="outputs/figures/32_driver_app.png" width="80%"></p>

| Deliverable | For | What it is |
|---|---|---|
| 📊 [Business briefing (PDF, 14 slides + appendix)](reports/deck.pdf) · [PPTX](reports/deck.pptx) | Operations, product, management | The case for an operator: evidence, value, a pilot roadmap and the first step |
| 🧪 [Notebooks 01-11](#how-the-study-is-built) | Data scientists, researchers | The analysis step by step, with the reasoning behind each choice |
| ✅ [Model card](reports/model_card.md) | Model risk, review | Inputs, validation and limits of the three models |
| 📱 [Driver app prototype](app/driver_app.html) | Anyone | One offline page: tap where you dropped off, get "stay" or "move" (download and open in a browser) |
| 🗺️ [Interactive archetype map](outputs/maps/mobility_archetypes.html) | Anyone | The five taxi market types with zone facts on hover |

## Research questions and how they were tested

| # | Question | How it is tested | Answer |
|---|---|---|---|
| RQ1 | Can tomorrow's ride-hailing requests be forecast per zone and hour? | Day-ahead LightGBM (Poisson) on 256 zones, only information known at the end of the previous day; time-ordered split with an untouched test period (Nov-Dec 2024); seasonal-naive benchmarks | **Yes**: 14.5 % error per zone-hour vs 22.0 % for "same hour last week" (−34 %) |
| RQ2 | Does the forecast tell a freed driver where to wait? | A one-zone move rule scored on realised outcomes of the test period, against staying, the busiest neighbour and an oracle | **Yes, on proxies**: +51 % requests per free driver, 71 % of the oracle's gain; earnings need a randomised test |
| RQ3 | What happens when many drivers follow it, and how should a pilot be tested? | A supply model in which drivers compete for requests; the rule at every compliance level; a driver-level A/B test and switchback designs (region × time block) simulated 200 times each against the true effect | **Cap the moves, test by area and time**: uncapped, the rule cuts utilisation by 13 % at 50 % compliance; capped, +1.4 %. A driver A/B test understates the effect by 39 %; 24 regions × 2-hour blocks for 4 weeks detect it |
| RQ4 | Do taxi zones fall into a few mobility archetypes, from behaviour alone? | 15 behaviour features, **no coordinates**; five algorithm families; a selection rule fixed before profiling; stability over data, time and design choices; spatial coherence as an out-of-model test | **Yes, five**, reproducible (bootstrap ARI 0.81) and 3.4× spatially coherent, but segments of a continuum, and of the **taxi** market only |

Decisions made before looking at results, so that the evidence could have gone the other way:

1. **The forecast test months were never used for any choice**: not for features, not for early stopping.
2. **The move rule was fixed before scoring it**: move one zone, only if the neighbour is at least 25 % better.
3. **Location was left out of the archetype features.** Spatial coherence then becomes a test the archetypes can fail.
4. **The number of archetypes was chosen by a written rule** (the most detailed k whose bootstrap ARI stays ≥ 0.75 with
   10th percentile ≥ 0.70), not by the best-looking map. Silhouette alone would have picked k = 2.

## What the data reveals

### 1 · Drivers go missing in two places, at opposite times

<p align="center"><img src="outputs/figures/26_ridehail_hourly_balance.png" width="100%"></p>

**69 %** of Uber / Lyft pick-ups start outside the Manhattan Core (taxis: 15 %). Riders wait **4.6 minutes** on
average, and drivers keep **77 %** of the fare. Requests per drop-off show where demand outruns the drivers who become
free locally: residential archetypes reach **1.7-2.1** at 4-7 h (people leave home, few trips end there), and from the
evening the airports and hubs run short: around midnight **17-19 %** of Uber requests there wait more than 8 minutes
for a driver.

<p align="center"><img src="outputs/figures/36_a_day_in_new_york.gif" width="520"></p>
<p align="center"><sub>One weekday, hour by hour: requests per drop-off in each zone (red: drivers missing). Made by
<code>python scripts/animate_day.py</code>.</sub></p>

### 2 · Tomorrow's demand, zone by zone and hour by hour

| Test period, Nov-Dec 2024 | Same hour last week | 4-week same-hour mean | **LightGBM, day-ahead** |
|---|---:|---:|---:|
| WAPE per zone and hour | 22.0 % | 18.3 % | **14.5 %** |
| WAPE, city total per hour | 12.1 % | 10.8 % | **7.4 %** |

<p align="center"><img src="outputs/figures/29_forecast_thanksgiving.png" width="100%"></p>

One global model for 256 zones, Poisson loss, trained January-August with early stopping on September-October. The
gain holds in every archetype (error 13.4-15.8 %, 29-39 % below the naive) and is largest on holidays: Thanksgiving
+18 % error for the naive forecast, −9 % for the model. The weak spot is New Year's Eve (−29 %), a day that a single
year of training data never shows.

### 3 · Where to wait: +51 % requests per free driver

**Score of a zone-hour** = forecast requests ÷ (drop-offs at that hour over the last four weeks + 1): the requests
waiting for each driver who becomes free there. After a drop-off the rule compares the current zone with its
neighbours and moves only if a neighbour is at least 25 % better.

| Nov-Dec 2024, weighted by real drop-offs | Driver moves | Requests per free driver | Uber requests with driver > 8 min away |
|---|---:|---:|---:|
| Stay where the trip ended | 0 % | 1.00 | 9.2 % |
| Move to the busiest neighbour | 74 % | 1.21 | 10.0 % |
| **Score, move only if +25 %** | **59 %** | **1.51** | **10.8 %** |
| Oracle (knows the real outcome) | 88 % | 1.72 | 11.4 % |

<p align="center"><img src="outputs/figures/31_where_to_wait_map.png" width="60%"></p>

"Busiest" is the wrong target, because busy zones are also full of drivers who have just dropped off there. Dividing
by drop-offs captures **71 %** of the oracle's gain. The recommended zones also had more requests whose driver was far
away, an independent sign that drivers really were missing there. The gain is largest at gateways (+88 %) and
smallest in outer-borough residential zones (+21 %). This is a **one-driver number**: finding 4 asks what happens when
many drivers follow the rule at once.

### 4 · At scale: cap the moves, and test by area and time, not by driver

<p align="center"><img src="outputs/figures/34_interference_at_scale.png" width="70%"></p>

Drivers who follow the same rule compete for the same requests. Notebook 11 makes that explicit with a simple supply
model (freed drivers = drop-offs; each waits in one zone for the hour and serves at most one request there) and
measures **utilisation**, the share of freed drivers who get a request within the hour (86 % with nobody moving).

| 50 % of drivers follow the suggestion | Drivers asked to move | Change in utilisation |
|---|---:|---:|
| Rule as written: every driver told to move, moves | 59 % | **−13.4 %** |
| **Capacity-aware**: each target accepts only its forecast gap | 3 % | **+1.4 %** |

The rule as written sends drivers from many zones into the same few targets; it helps only while fewer than about
15 % of drivers follow it. The capacity-aware version uses forecasts only and helps at every compliance level. The
realistic gain at scale is a few percent, not 51 %.

<p align="center"><img src="outputs/figures/35_switchback_design.png" width="100%"></p>

How to measure it, with each design simulated 200 times against the true (simulated) effect:

| Design | Bias | Verdict |
|---|---:|---|
| Driver-level A/B test: half the drivers see the suggestion | **−39 %** | Treated and control drivers share the same zones: not the effect of a roll-out |
| Switchback, each zone randomised separately | +14.5 % | Movers spill into neighbouring control zones |
| **Switchback, 24 regions × 2-hour blocks** | +5 % | Chosen: **4 weeks** detect the effect (detectable 0.8 % vs effect 1.35 %); 1 week cannot |

The supply model has no carry-over between hours, no cruising, no prices and no cancellations, and its only
randomness is the assignment: it is a design tool, and an A/A period in the real pilot sets the final length
[Johari et al., 2022; Bojinov, Simchi-Levi & Zhao, 2023].

### 5 · The foundation: five taxi markets, drawn without a map

The forecast uses these market types as a feature and reports its error by them; an operator can plan by five
market types instead of hundreds of zones.

<p align="center"><img src="outputs/figures/19_archetype_map.png" width="65%"></p>

| Archetype | Zones | Taxi trips | Signature |
|---|---:|---:|---|
| 🟦 **Manhattan Core** | 45 | 83.9 % | Short trips (2.6 mi), 23 % tips, 94 % of trips stay in Manhattan |
| 🟧 **Gateways & Pick-up Hubs** | 28 | 9.5 % | JFK, LaGuardia, Financial District: trips start here, evening-rush pick-ups |
| 🟪 **Inner-Ring Neighbourhoods** | 46 | 4.8 % | Williamsburg, Astoria, Lower East Side: net arrivals, 32 % at night |
| 🟩 **Outer-Borough Residential** | 70 | 1.2 % | Bronx, south Brooklyn: morning departures, 9.8 mi trips |
| 🟥 **Airport Catchment** | 37 | 0.6 % | South-east Queens: 46 % of trips to or from an airport |

K-Means on 15 standardised features (trip intensity, trip profile, time of day and week, connectivity). Names were
given after clustering, from rules on the centroids, and a depth-4 decision tree on the raw features reproduces **85 %**
of assignments, so every zone's archetype can be explained in a sentence.

<p align="center"><img src="outputs/figures/16_archetype_signatures.png" width="90%"></p>

### 6 · Stable and spatially coherent, but a continuum

| Check | Result |
|---|---|
| 200 bootstrap resamples of zones | ARI mean **0.81** (10th percentile 0.72) |
| Independent fits on Jan-Jun vs Jul-Dec | ARI **0.89** |
| Each 2024 month scored with the annual model | **94 %** of zones keep their archetype |
| Seeds, activity thresholds | ARI 0.89-1.00, 0.90-0.94 |
| Neighbouring zones in the same archetype vs 999 random relabellings | **74 %** vs 22 % (lift 3.4, p = 0.001) |
| DBSCAN / HDBSCAN | At most 2 dense groups, up to 60 % noise |

<p align="center"><img src="outputs/figures/15_spatial_coherence.png" width="85%"></p>

A model that never saw a map drew recognisable parts of the city. The moderate silhouette (0.28) and the density
methods agree that the borders are soft: these are segments of a continuum, so each zone's distance to its archetype
is published with it. k = 6 (a Downtown nightlife district) missed the stability rule by 0.001 and is the candidate for
the next review.

### 7 · Taxis are not mobility, and a monitor must check supply first

<p align="center"><img src="outputs/figures/23_monitoring_2025.png" width="90%"></p>

- Taxis carry **34 %** of taxi + Uber / Lyft trips in the Manhattan Core but **under 2 %** in the outer-borough
  archetypes: the archetypes describe the taxi market, which is why findings 1-3 use every Uber and Lyft trip.
- Re-scoring each month is a drift monitor. In Q1 2025, 40 % of airport-catchment zones switched archetype each month
  (2024: 4 %). The cause was the **data supply**: one technology vendor's outer-borough pick-ups grew +291 % to +522 %.
  Rule adopted: split any change by vendor and service before reading it as demand.
- Congestion pricing (2025), compared like with like inside the Manhattan Core archetype: taxi pick-ups **+11.0 %**
  inside the charging zone vs **+6.4 %** outside. No sign of a drop; descriptive, not causal.

## What a ride-hailing operator gets

<p align="center"><img src="outputs/figures/33_pilot_roadmap.png" width="90%"></p>

| When | What | Needs |
|---|---|---|
| **Week 8** | Diagnostic on the operator's own trips: day-ahead forecast per hexagon and hour with an honest backtest, shortage map by hour and service, offline score of the where-to-wait rule | 6-12 months of trips, driver online / idle status, rain and calendar data |
| **Month 3** | Forecast in daily operations: incentives and shortage alerts placed per area and hour | An operations counterpart |
| **Month 4-8** | Switchback pilot in one city: the capacity-aware suggestion in the driver app, 24 regions × 2-hour blocks for at least 4 weeks after an A/A period, measuring requests per online hour, pick-up times and empty kilometres | Driver-app change, pilot approval |

Durations are planning estimates, not measured results.

**Related project:** [How far is your walk to the bus or train?](../jakarta-walk-to-transit/) maps, street by
street, where Jakarta's first kilometre to a BRT or rail station is missing: the short trips a driver waits for.

## What is measured, and what is assumed

| Result | Evidence | Status |
|---|---|---|
| Five taxi archetypes, their stability and spatial coherence | 39.7 M taxi trips, 2024 | **Measured** |
| Ride-hailing waits, imbalances, driver share of fare | 229 M Uber / Lyft trips, 2024 | **Measured** |
| Day-ahead forecast accuracy | Two untouched test months | **Measured** out of sample |
| Requests per free driver under the move rule | Realised requests and drop-offs in the test months | **Proxy**: no idle drivers, cancellations or surge prices are recorded |
| Effect at scale, bias of each test design, pilot length | Supply model in notebook 11 | **Simulation** under stated assumptions |
| Higher driver earnings | Not in the data | **Assumed**: needs the switchback pilot |
| Transfer to Indonesian cities | Not in the data | **Method transfers; levels must be refitted**: motorbike taxis, food delivery, rain, odd-even plate rules, hexagon grids instead of taxi zones |

The offline test moves one driver while all others stay; notebook 11 shows why that number cannot be promised at
scale, and designs the experiment that can measure the real one.

## Built on published research

| Paper | Used for |
|---|---|
| González, Hidalgo & Barabási (2008), *Nature* · Batty (2013) | Mobility as regular, place-bound patterns: why zone-level behaviour is a meaningful unit |
| Yuan, Zheng & Xie (2012), *KDD* · Liu et al. (2012), *Landsc. Urban Plan.* · Zheng et al. (2014), *ACM TIST* | Discovering the function of urban areas from trip origins, destinations and time profiles |
| Ferreira et al. (2013), *IEEE TVCG* | NYC taxi records as a lens on urban activity, and their biases |
| Ben-Hur, Elisseeff & Guyon (2002) · Hennig (2007), *CSDA* · von Luxburg (2010) | Stability as the criterion for choosing the number of clusters |
| Rousseeuw (1987) · Davies & Bouldin (1979) · Hubert & Arabie (1985) | Silhouette, Davies-Bouldin and the adjusted Rand index |
| Ester et al. (1996) · Campello, Moulavi & Sander (2013) | DBSCAN / HDBSCAN: testing whether natural dense clusters exist |
| Cliff & Ord (1981) | Join-count test of spatial autocorrelation against a permutation null |
| Moreira-Matias et al. (2013), *IEEE T-ITS* · Ke et al. (2017), *Transp. Res. C* · Yao et al. (2018), *AAAI* | Short-term taxi and ride-hailing demand forecasting per zone and hour |
| Ke et al. (2017), *NeurIPS* · Makridakis, Spiliotis & Assimakopoulos (2022), *IJF* | LightGBM, and the M5 evidence that one global boosted model beats per-series models |
| Hyndman & Koehler (2006), *IJF* · Hyndman & Athanasopoulos (2021) | Naive benchmarks and scale-free error measures (WAPE) |
| Frechette, Lizzeri & Salz (2019), *AER* · Buchholz (2022), *Rev. Econ. Stud.* | NYC taxi drivers' search for passengers: where supply and demand fail to meet |
| Castillo, Knoepfle & Weyl (2025), *Manag. Sci.* | Why driver shortages show up as long pick-up times ("wild goose chases") |
| Oda & Joe-Wong (2018), *INFOCOM* · Xu et al. (2018), *KDD* | Fleet repositioning and order dispatch on real ride-hailing data |
| Johari et al. (2022), *Manag. Sci.* · Bojinov, Simchi-Levi & Zhao (2023), *Manag. Sci.* | Interference in two-sided markets; switchback experiments for the pilot |
| Huang et al. (2019), Grab-Posisi | Southeast Asian ride-hailing GPS data (Jakarta): the path to an Indonesian refit |

## How the study is built

**Part A · Taxi archetypes** (yellow and green taxis, 2024; Q1 2025 for monitoring)

| Notebook | Question |
|---|---|
| [01 · Data acquisition](notebooks/01_data_acquisition.ipynb) | What is published, and what does it cover? |
| [02 · Cleaning and EDA](notebooks/02_data_cleaning_eda.ipynb) | Which records are unusable? Six auditable rules, 95.0 % kept |
| [03 · Feature engineering](notebooks/03_spatial_feature_engineering.ipynb) | How is a zone's behaviour described without its location? |
| [04 · Clustering](notebooks/04_geospatial_clustering.ipynb) | Which algorithm and which k, by a rule fixed in advance? |
| [05 · Validation](notebooks/05_cluster_validation.ipynb) | Stable over data, time, design choices and space? |
| [06 · Profiling](notebooks/06_cluster_profiling.ipynb) | What defines each archetype, and can a short tree explain it? |
| [07 · Mobility insights](notebooks/07_mobility_insights.ipynb) | Representativeness, monitoring and a policy comparison |

**Part B · Ride-hailing marketplace** (all Uber and Lyft trips, 2024)

| Notebook | Question |
|---|---|
| [08 · Marketplace](notebooks/08_ridehail_marketplace.ipynb) | Where and when do riders wait, and where do drivers go missing? |
| [09 · Demand forecast](notebooks/09_demand_forecast.ipynb) | How well can tomorrow's requests be forecast per zone and hour? |
| [10 · Where to wait](notebooks/10_where_to_wait.ipynb) | Does a forecast-based move rule find drivers more requests? |
| [11 · Switchback experiment](notebooks/11_switchback_experiment.ipynb) | What happens when many drivers follow it, and how should the pilot be tested? |

## Reproduce

```bash
git clone https://github.com/annisautama/Portofolio.git
cd Portofolio/projects/other-applied-ml/mobility/ride-hailing-driver-positioning
pip install -r requirements.txt
pytest -q                     # 24 tests, also run in CI
```

The zone-level aggregates are committed, so notebooks 03-11 run immediately. To rebuild them from the raw TLC files:
`python -m src.data_loader`, `python -m src.preprocessing` and `python -m src.pipeline` (taxis, about 1.3 GB), then
`python -m src.ridehail` (twelve Uber / Lyft files of about 480 MB, downloaded one at a time and deleted after
aggregation). `python app/build_driver_app.py` rebuilds the driver app and `python scripts/make_briefing_figures.py` the overview
and roadmap figures; `streamlit run app/streamlit_app.py` (or
`docker compose up --build`) opens the archetype dashboard.

```text
urban-mobility-geospatial-clustering/
├── notebooks/   01-07 taxi archetypes · 08-11 ride-hailing marketplace, forecast, where to wait, experiment design
├── src/         data_loader, preprocessing, features, clustering, validation, profiling, pipeline, monitoring,
│                ridehail, forecasting, positioning, experiment, visualization
├── data/        zones/ (polygons, adjacency) · processed/ (zone-level aggregates) · README.md (sources, rules)
├── models/      archetype_model.joblib
├── outputs/     figures/ · tables/ · maps/mobility_archetypes.html
├── reports/     deck.pdf (.pptx) · model_card.md · final_metrics.json
├── app/         driver_app.html (phone-app prototype) · streamlit_app.py (archetype dashboard)
├── scripts/     make_briefing_figures.py (overview and roadmap figures)
└── tests/       24 tests: cleaning rules, features, selection rule, saved model, ride-hail aggregation,
                 forecast features use only the past, move rule, supply conservation, capacity cap, app data
```

All randomness is seeded; every number in this README comes from the executed notebooks and
[`reports/final_metrics.json`](reports/final_metrics.json). Nothing below a zone-hour count is stored, so no
individual trip can be traced.

## References

- Batty, M. (2013). *The New Science of Cities*. MIT Press.
- Ben-Hur, A., Elisseeff, A., & Guyon, I. (2002). A stability based method for discovering structure in clustered data. *Pacific Symposium on Biocomputing*, 7, 6-17.
- Bojinov, I., Simchi-Levi, D., & Zhao, J. (2023). Design and analysis of switchback experiments. *Management Science*, 69(7), 3759-3777.
- Buchholz, N. (2022). Spatial equilibrium, search frictions, and dynamic efficiency in the taxi industry. *Review of Economic Studies*, 89(2), 556-591.
- Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). Density-based clustering based on hierarchical density estimates. *PAKDD 2013*, LNCS 7819, 160-172.
- Castillo, J. C., Knoepfle, D. T., & Weyl, E. G. (2025). Matching and pricing in ride hailing: Wild goose chases and how to solve them. *Management Science*, 71(5), 4377-4395.
- Cliff, A. D., & Ord, J. K. (1981). *Spatial Processes: Models and Applications*. Pion.
- Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 1(2), 224-227.
- Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *KDD-96*, 226-231.
- Ferreira, N., Poco, J., Vo, H. T., Freire, J., & Silva, C. T. (2013). Visual exploration of big spatio-temporal urban data: A study of New York City taxi trips. *IEEE Transactions on Visualization and Computer Graphics*, 19(12), 2149-2158.
- Frechette, G. R., Lizzeri, A., & Salz, T. (2019). Frictions in a competitive, regulated market: Evidence from taxis. *American Economic Review*, 109(8), 2954-2992.
- González, M. C., Hidalgo, C. A., & Barabási, A.-L. (2008). Understanding individual human mobility patterns. *Nature*, 453, 779-782.
- Hennig, C. (2007). Cluster-wise assessment of cluster stability. *Computational Statistics & Data Analysis*, 52(1), 258-271.
- Huang, X., Yin, Y., Lim, S., Wang, G., Hu, B., Varadarajan, J., Zheng, S., Bulusu, A., & Zimmermann, R. (2019). Grab-Posisi: An extensive real-life GPS trajectory dataset in Southeast Asia. *Proceedings of the 3rd ACM SIGSPATIAL International Workshop on Prediction of Human Mobility (PredictGIS 2019)*.
- Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2, 193-218.
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts.
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679-688.
- Johari, R., Li, H., Liskovich, I., & Weintraub, G. Y. (2022). Experimental design in two-sided platforms: An analysis of bias. *Management Science*, 68(10), 7069-7089.
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30.
- Ke, J., Zheng, H., Yang, H., & Chen, X. (2017). Short-term forecasting of passenger demand under on-demand ride services: A spatio-temporal deep learning approach. *Transportation Research Part C*, 85, 591-608.
- Liu, Y., Wang, F., Xiao, Y., & Gao, S. (2012). Urban land uses and traffic "source-sink areas": Evidence from GPS-enabled taxi data in Shanghai. *Landscape and Urban Planning*, 106(1), 73-87.
- Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting*, 38(4), 1346-1364.
- Moreira-Matias, L., Gama, J., Ferreira, M., Mendes-Moreira, J., & Damas, L. (2013). Predicting taxi-passenger demand using streaming data. *IEEE Transactions on Intelligent Transportation Systems*, 14(3), 1393-1402.
- NYC Taxi & Limousine Commission (2024-2025). TLC Trip Record Data. https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- Oda, T., & Joe-Wong, C. (2018). MOVI: A model-free approach to dynamic fleet management. *IEEE INFOCOM 2018*, 2708-2716.
- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53-65.
- von Luxburg, U. (2010). Clustering stability: An overview. *Foundations and Trends in Machine Learning*, 2(3), 235-274.
- Xu, Z., Li, Z., Guan, Q., Zhang, D., Li, Q., Nan, J., Liu, C., Bian, W., & Ye, J. (2018). Large-scale order dispatch in on-demand ride-hailing platforms: A learning and planning approach. *KDD 2018*, 905-913.
- Yao, H., Wu, F., Ke, J., Tang, X., Jia, Y., Lu, S., Gong, P., Ye, J., & Li, Z. (2018). Deep multi-view spatial-temporal network for taxi demand prediction. *AAAI 2018*.
- Yuan, J., Zheng, Y., & Xie, X. (2012). Discovering regions of different functions in a city using human mobility and POIs. *KDD 2012*, 186-194.
- Zheng, Y., Capra, L., Wolfson, O., & Yang, H. (2014). Urban computing: Concepts, methodologies, and applications. *ACM Transactions on Intelligent Systems and Technology*, 5(3), 38.

The trip data remain subject to the terms of the NYC Taxi & Limousine Commission, which does not guarantee the accuracy
or completeness of every record. The text, code and figures in this project are my own work; published results are
cited where they are used. Not affiliated with any ride-hailing company.
