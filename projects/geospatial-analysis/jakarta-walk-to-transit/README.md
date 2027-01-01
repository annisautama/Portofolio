# How Far Is Your Walk to Transjakarta?

### Walking access to Jakarta's bus network, measured along 22,000 km of real streets for 10.4 million residents.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![GeoPandas](https://img.shields.io/badge/GeoPandas-Geospatial-139C5A?style=for-the-badge)
![SciPy](https://img.shields.io/badge/SciPy-Network_Routing-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Overture Maps](https://img.shields.io/badge/Overture_Maps-Streets-4B5563?style=for-the-badge)
[![Tests](https://img.shields.io/github/actions/workflow/status/annisautama/Portofolio/jakarta-walk-to-transit-tests.yml?branch=main&style=for-the-badge&logo=pytest&logoColor=white&label=Tests)](https://github.com/annisautama/Portofolio/actions/workflows/jakarta-walk-to-transit-tests.yml)

<p align="center"><img src="outputs/figures/01_walk_maps.png" width="100%"></p>

## In one minute

- **The question.** A map says the bus stop is 500 metres away. But you cannot walk through a river, a rail line, a
  toll road or a gated housing estate. How far is the walk really?
- **What was done.** Every street and alley in Jakarta from Overture Maps, every stop from the official Transjakarta
  timetable feed (November 2026), and where people live from a 30-metre population grid. Walking distances are
  computed along the streets, for an average walker (1.25 m/s) and an older walker (0.91 m/s).
- **What it shows.**
  - **85 %** of residents can walk to a Transjakarta stop of some kind within 10 minutes. The Mikrotrans (JakLingko)
    feeder routes reach deep into neighbourhoods.
  - Only **15 %** can walk to a **BRT station** within 10 minutes. For an older walker it is **8 %**.
  - The walk is a median **1.45 times** the straight-line distance. **19 %** of residents live within 10 minutes of a
    BRT station as the crow flies, but not on foot.
- **Why it matters.** Most trips to the BRT start with a feeder bus, a long walk or a motorbike taxi. The map shows
  where that first kilometre is missing, street by street.

<p align="center"><img src="outputs/figures/04_app.png" width="100%"></p>

| Deliverable | What it is |
|---|---|
| 🗺️ [Web app](app/walk_to_transjakarta.html) | Click any point in Jakarta: the streets you can reach on foot within your time budget light up, with the nearest BRT station and stop. One offline HTML file (download and open in a browser) |
| 📊 [Metrics](reports/metrics.json) · [tables](outputs/tables) | Every number in this README, by city and walking speed |
| 🧪 [Code](src) · [tests](tests) | Network building, routing and summaries, with 7 tests run in CI |

## What the data reveals

### 1 · Most Jakartans live near a bus stop; few live near a BRT station

<p align="center"><img src="outputs/figures/02_share_within.png" width="70%"></p>

| Residents beyond a 10-minute walk | Average walker (1.25 m/s) | Older walker (0.91 m/s) |
|---|---:|---:|
| To a Transjakarta stop of any kind | 14.7 % | 27.7 % |
| To a BRT station | 84.7 % | 91.5 % |

The two networks do different jobs. The BRT has 536 stops at 257 stations on 31 routes; the whole network has 7,634
stops, most of them on the 98 Mikrotrans feeder routes that run through neighbourhoods. A resident who is "near
Transjakarta" is usually near a feeder, not near the trunk line.

### 2 · The walk is half as long again as the map suggests

<p align="center"><img src="outputs/figures/03_detour.png" width="70%"></p>

For residents more than 200 m from a BRT station, the walk along streets is a median **1.45×** the straight line,
and **2.3×** or more for one in ten. **19 %** of residents look within 10 minutes of a station on a map but are not
on foot. Rivers, rail lines, toll roads and dead-end alleys force detours. Straight-line buffers, the usual way of
drawing a station's catchment, overstate access [Gutiérrez & García-Palomares, 2008].

### 3 · The gap is largest in North and West Jakarta

| City | Residents (M) | Beyond 10 min of a BRT station | Beyond 10 min of any stop |
|---|---:|---:|---:|
| Jakarta Pusat | 0.8 | 59.8 % | 4.0 % |
| Jakarta Selatan | 2.2 | 84.5 % | 10.8 % |
| Jakarta Timur | 2.9 | 86.5 % | 13.1 % |
| Jakarta Barat | 2.7 | 86.7 % | 17.2 % |
| Jakarta Utara | 1.8 | 90.7 % | 23.8 % |

Central Jakarta is served by many corridors. In North Jakarta almost a quarter of residents are more than 10 minutes
from any stop at all.

## Who can use this

| User | Question the map answers |
|---|---|
| Transit planners | Where would a new feeder route or a pedestrian bridge shorten the walk for the most people? |
| Ride-hailing and motorbike taxi operators | Where is the first and last kilometre to the BRT missing, so short feeder trips are likely? Where should pick-up points near stations go? |
| Property and retail | Which sites are truly within walking distance of a station, not just close on a map? |
| Residents | How long is my walk, and is there a closer stop than the one I use? |

## What is measured, and what is assumed

| Item | Source | Status |
|---|---|---|
| Street network, 22,065 km after removing toll roads and streets closed to pedestrians | Overture Maps, release 2026-12-16.0 | **Measured**, as mapped: missing footpaths or shortcuts lengthen some walks |
| Stop locations | Official Transjakarta GTFS, November 2026 | **Measured**; tourist loops excluded |
| Where residents live | High Resolution Settlement Layer, 30 m grid | **Modelled** population (10.36 M in mainland Jakarta) |
| Walking speed | 1.25 m/s design value [Giannoulaki & Christoforou, 2024]; 0.91 m/s for older pedestrians [Fitzpatrick et al., 2006] | **Assumed**, constant along the walk |
| Waiting at crossings, pavements, stairs to BRT bridges, heat and rain | Not in the data | **Not modelled**: real walks are longer |
| KRL, MRT and LRT stations | No clean open station layer | **Not included yet**: rail-served areas look worse than they are |

Streets farther than 250 m from any mapped street are left out (0.5 % of residents); fragments of the street map
that do not connect to the main network (9 % of street nodes) are removed so homes do not get stranded on them.

## How it is built

1. **Streets.** Overture road segments in a bounding box around mainland Jakarta, split at their connectors into a
   network of 326,372 nodes and 409,231 edges. Toll roads and segments closed to pedestrians are dropped
   (`src/network.py`).
2. **Stops.** Every stop served by at least one route in the official GTFS feed; a stop is a BRT stop when a BRT
   route serves it.
3. **Walking distance.** Each stop is joined to its nearest street node by the straight-line distance; a
   multi-source Dijkstra search gives the walk from every street node to the nearest stop (`src/access.py`).
4. **Residents.** Each 30 m population cell is joined to its nearest street node and inherits that node's walk, plus
   the straight-line distance to it.
5. **App.** The network is packed into the HTML page (5.6 MB); the browser runs its own shortest-path search when
   you click.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/build_data.py     # raw Overture files and GTFS in data/raw (see data/README.md)
python scripts/analyse.py        # metrics, tables, figures
python app/build_app.py          # the web app
pytest -q                        # 7 tests, also run in CI
```

```
jakarta-walk-to-transit/
├── app/         walk_to_transjakarta.html (web app) · template.html · build_app.py
├── data/        README.md (sources) · processed/ (stops, population, city boundaries)
├── outputs/     figures/ · tables/
├── reports/     metrics.json
├── scripts/     build_data.py · analyse.py
├── src/         network.py (street network) · access.py (walking distance) · config.py (fixed choices)
└── tests/       walkable rules, edge splitting, nearest-stop routing, published metrics
```

## References

- El-Geneidy, A., Grimsrud, M., Wasfi, R., Tétreault, P., & Surprenant-Legault, J. (2014). New evidence on walking distances to transit stops: Identifying redundancies and gaps using variable service areas. *Transportation*, 41(1), 193-210.
- Fitzpatrick, K., Turner, S., Brewer, M., et al. (2006). *Improving Pedestrian Safety at Unsignalized Crossings*. TCRP Report 112 / NCHRP Report 562. Transportation Research Board.
- Giannoulaki, M., & Christoforou, Z. (2024). Pedestrian walking speed analysis: A systematic review. *Sustainability*, 16(11), 4813.
- Gutiérrez, J., & García-Palomares, J. C. (2008). Distance-measure impacts on the calculation of transport service areas using GIS. *Environment and Planning B: Planning and Design*, 35(3), 480-503.
- Moreno, C., Allam, Z., Chabaud, D., Gall, C., & Pratlong, F. (2021). Introducing the "15-Minute City": Sustainability, resilience and place identity in future post-pandemic cities. *Smart Cities*, 4(1), 93-111.
- Tiecke, T. G., Liu, X., Zhang, A., et al. (2017). Mapping the world population one building at a time. arXiv:1712.05839.

Data: © Overture Maps Foundation and OpenStreetMap contributors (ODbL); Transjakarta GTFS feed; High Resolution
Settlement Layer, Meta and CIESIN (CC BY 4.0). Not affiliated with Transjakarta.
