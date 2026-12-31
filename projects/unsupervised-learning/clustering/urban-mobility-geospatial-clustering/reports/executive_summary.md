# Executive Summary: NYC Taxi Mobility Archetypes

**Audience:** taxi fleet and dispatch operators, airport ground-transport teams, city transport analysts (TLC / DOT)
**Decision requested:** adopt the five archetypes as the common segmentation for taxi operations reporting and for a
monthly data-quality monitor. Do **not** use them for neighbourhood-level transport investment until ride-hail and
public-transport data are added.

---

## 1. The question

New York's 263 taxi zones are managed one by one, or by borough. Neither matches how the taxi market actually works.
**Which zones behave alike, and what does that mean for where and when taxis are needed?**

## 2. The answer, in one line each

- **Five mobility archetypes** describe the 226 zones with regular taxi service. They come from behaviour alone (volume,
  timing, trip length, destinations), yet they form clear areas on the map.
- **The taxi market is two networks.** A Manhattan core with 84 % of trips, linked radially to airports and
  inner neighbourhoods, and an outer-borough market where taxis act as a local car service with 1–2 % of ride-hail trips.
- **Monthly re-scoring works as an early-warning system.** In Q1 2025 it flagged a change in how outer-borough taxi
  trips are supplied (one technology vendor grew 4–6×) before anyone read it as a demand shift.

## 3. The five archetypes

| Archetype | Zones | Share of taxi trips | What defines it | Typical zones |
|---|---:|---:|---|---|
| **Manhattan Core** | 45 | 83.9 % | Very high volume, short slow trips inside Manhattan, high tips | Midtown, Upper East / West Side, Chelsea, Villages |
| **Gateways & Pick-up Hubs** | 28 | 9.5 % | Trips start here, evening-rush pick-ups, long trips | JFK, LaGuardia, Financial District, Downtown Brooklyn |
| **Inner-Ring Neighbourhoods** | 46 | 4.8 % | Net arrivals at night and weekends | Lower East Side, Williamsburg, Astoria, Park Slope |
| **Outer-Borough Residential** | 70 | 1.2 % | Morning departures, long trips, mostly cash, local trips | Bronx, Flatbush, Canarsie, East New York |
| **Airport Catchment** | 37 | 0.6 % | Almost half of trips go to or from an airport | South-east Queens around JFK |

35 zones (mostly Staten Island) have fewer than 5 taxi trips a day and are reported separately, not forced into a segment.

## 4. Why the segmentation can be trusted

| Test | Result |
|---|---|
| Data: 200 bootstrap resamples of zones | Mean agreement (ARI) **0.81** with the full-data segmentation |
| Time: model fitted separately on Jan–Jun and Jul–Dec 2024 | Agreement **0.89** |
| Time: each 2024 month scored with the annual model | **94 %** of zones keep their archetype; the Manhattan core never changes |
| Space: no coordinates were model inputs | Neighbouring zones share an archetype **3.4×** more often than chance (74 % vs 22 %) |
| Explainability: a 4-level decision tree on raw features | Reproduces **85 %** of assignments |

The number of archetypes was set by a rule fixed **before** looking at the segments: the most detailed segmentation that
stays reproducible. Six segments (splitting off a Downtown nightlife district) missed that bar narrowly and are a
candidate for the next review.

## 5. What it changes

| Use | Insight | Action |
|---|---|---|
| **Fleet positioning** | The core is 85 % of weekday pick-ups, but the gateway share swings from 8 % (8:00) to 19 % (midnight) | Dispatch guidance by archetype × hour (5 × 24 table) instead of 263 zones |
| **Airport planning** | JFK and LaGuardia behave like office districts (evening-peak pick-ups) and draw their own residential catchment | Plan airport taxi supply with the gateway profile, not borough averages |
| **Data monitoring** | 40 % of airport-catchment zones changed archetype each month in Q1 2025 (2024: 4 %), driven by a single vendor's 4–6× growth | Before acting on a change, split it by vendor and service; publish a monthly drift report |
| **Policy evaluation** | Comparing like with like (core zones inside vs outside the congestion charging zone): pick-ups inside grew +11.0 % vs +6.4 % | No sign of a drop in taxi trips; archetypes give a fair comparison group for a full causal study |

## 5b. Ride-hailing: where should a driver wait?

Adding all 229 M Uber / Lyft trips of 2024 turns the segmentation into a marketplace tool:

| Question | Result (test period Nov-Dec 2024 where relevant) |
|---|---|
| Where is ride-hail demand? | 69 % outside the Manhattan Core (taxis: 15 %); riders wait 4.6 min on average |
| Where are drivers missing? | Residential zones at 4-7 h (1.7-2.1 requests per drop-off); airports and hubs late evening (17-19 % of Uber drivers > 8 min away around midnight) |
| How many requests tomorrow, per zone and hour? | Day-ahead LightGBM: WAPE 14.5 % vs 22.0 % for the same hour last week (-34 %) |
| Stay or move after a drop-off? | A one-zone move rule reaches +51 % requests per free driver vs staying, 71 % of an oracle's gain |

The same method applies to ride-hailing and delivery in Indonesian cities, with motorbike taxis, rain and hexagon
grids as the main adaptations. Next step: a randomised test in which half of the drivers see the suggestion,
measuring idle time and earnings.

## 6. Risks and limits

| Risk | Mitigation |
|---|---|
| **Taxis are 16 % of ride-hail trips** (34 % in the core, under 2 % in outer-borough archetypes) | Use the outer archetypes only for taxi decisions; add Uber / Lyft and transit data before any equity or investment use |
| Segments are parts of a continuum (silhouette 0.28), not sharply separated groups | Publish each zone's distance to its archetype; treat boundary zones as mixed |
| Data supply changes (new vendors, dispatch channels) look like demand changes | Vendor split in every monthly report; refit only after the supply is understood |
| Archetypes depend on the chosen features (time-of-day features matter most) | Feature groups are part of the documented definition; changes go through review |
| Congestion-pricing comparison is descriptive, one quarter | Extend to a difference-in-differences study with monthly pre-period data |

## 7. Recommendation

| Phase | Scope | Exit criterion |
|---|---|---|
| **1. Adopt (month 1)** | Archetype map and profiles in operations reporting | Dispatch and airport teams use the 5 × 24 demand table |
| **2. Monitor (months 1–3)** | Monthly re-scoring + vendor split, drift report | Switch rates back inside the 2024 range, or explained |
| **3. Extend (quarter 2)** | Uber / Lyft added for the marketplace analysis (done); add subway entries; re-fit archetypes on all ride-hail; re-test k = 6 | Archetypes valid for all ride-hail, not only taxis |
| **4. Pilot the driver rule** | Randomised test of the where-to-wait suggestion | Higher earnings per online hour for drivers who see it |

---

*Details:* [README](../README.md) · [Model card](model_card.md) · [Slides](executive_summary_deck.pdf) ·
[Final metrics](final_metrics.json) · [Interactive map](../outputs/maps/mobility_archetypes.html)
