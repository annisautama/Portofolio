# 🧩 Clustering

### Turning thousands of entities into a few groups people can act on, and proving the groups are real.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Clustering-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![HDBSCAN](https://img.shields.io/badge/DBSCAN_%7C_HDBSCAN-Density-6A1B9A?style=for-the-badge)
![GeoPandas](https://img.shields.io/badge/GeoPandas-Geospatial-139C5A?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployment-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

---

Clustering groups rows so that members of a group are more similar to each other than to members of other groups.
It is the most used unsupervised technique in business, for customer segments, store and region archetypes, network
cells, product families and patient sub-types.

It is also the easiest to fool yourself with: **every clustering algorithm returns clusters**, even on random noise.
The work that separates a senior practitioner is the evidence around the algorithm: is there structure at all, is it
stable, does it recover something the model was not given, and can someone act on it?

← Back to the [Unsupervised Learning overview](../)

---

# 1️⃣ What Clustering Answers (and What It Does Not)

| Clustering can answer | Clustering cannot answer on its own |
|---|---|
| Which entities behave alike? | Why they behave alike (that needs domain analysis or causal design) |
| How many meaningfully different behaviours are there, at a given level of detail? | The "true" number of clusters (it depends on the decision) |
| Which segment does a new entity belong to? | Whether acting on a segment works (that needs a pilot or A/B test) |
| Has an entity's behaviour changed? | Whether the change is real or a change in the data supply |

---

# 2️⃣ Choosing the Algorithm

| Family | Algorithms | Cluster shape it assumes | Best for | Weakness |
|---|---|---|---|---|
| **Centroid** | K-Means, mini-batch K-Means, K-Medoids | Round, similar size | Actionable segments; scoring new rows by nearest centroid | Forces every row into k groups; sensitive to scale and outliers |
| **Hierarchical** | Ward, average, complete linkage | Depends on linkage | A tree of segments at several levels of detail | Unstable under resampling; O(n²) |
| **Constrained** | Spatially constrained Ward, connectivity-constrained agglomerative | Contiguous regions | Districts, territories, sales regions | Trades separation for contiguity |
| **Probabilistic** | Gaussian mixture | Elliptical, soft membership | Overlapping groups; membership probabilities | Many parameters; unstable for larger k |
| **Density** | DBSCAN, HDBSCAN, OPTICS | Arbitrary shape, with noise | Testing whether natural dense groups exist; spatial hot spots | A continuum becomes one blob + "noise"; ε / min-size sensitive |
| **Graph / spectral** | Spectral clustering, Leiden / Louvain on k-NN graphs | Connectivity | Networks, embeddings, single-cell data | Hyperparameters; harder to score new rows |

**Rule of thumb:** use a density method to ask *"is there natural structure?"*, and a centroid method to deliver
*"k groups someone can act on"*. When the two disagree, that disagreement is the most important finding.

---

# 3️⃣ The Clustering Workflow

```text
Decision & unit  →  Behaviour features (leave something out as a test)  →  Transform, clip, scale
       →  Explore shape (PCA / UMAP, density methods)  →  Fit several families for k = 2 … K
       →  Validate: internal + stability + held-out property  →  Select with a pre-written rule
       →  Profile & name  →  Explain with a shallow tree  →  Score new periods & monitor drift
```

---

# 4️⃣ Advanced Concepts That Matter in Practice

### 1. Distance is the model
K-Means minimises squared Euclidean distance in the space you give it. A feature in dollars next to a feature in
percent means the dollars decide the clusters. Log or `asinh` heavy-tailed counts, clip extreme percentiles,
standardise, and check that no single feature group dominates (a drop-one-group ablation shows this).

### 2. Ask whether clusters exist before choosing how many
Compare internal scores with those of a permuted or uniform reference (the gap-statistic idea), and run DBSCAN / HDBSCAN.
If density methods find one blob plus a lot of noise, the data is a **continuum**: segments can still be useful, but
they must be reported with each member's distance to its centroid, not as hard natural types.

### 3. Internal metrics are biased toward the obvious split
Silhouette, Davies-Bouldin and Calinski-Harabasz reward compact, separated, convex groups. They almost always favour
small k. In the urban mobility project silhouette would choose **k = 2** (Manhattan vs everything else), which is true
and useless.

### 4. Stability is the closest thing to a test set
Measure agreement (Adjusted Rand Index) between solutions under:
- **Bootstrap** resamples of rows
- **Time**: independent fits on two periods, and new months scored with the old model
- **Seeds**, **thresholds** and **preprocessing** choices
- **Feature ablation**: drop one feature group at a time

A segment that does not survive these is an artefact.

### 5. Hold out a property and see if it comes back
Leave something meaningful out of the inputs (location, revenue, a known label) and test whether clusters recover it,
with a permutation test for significance. It turns an unfalsifiable exercise into one that can fail.

### 6. Write the selection rule before profiling
*"Largest k with mean bootstrap ARI ≥ 0.75, 10th percentile ≥ 0.70, at least 3 segments, none below 10 members."*
Written in code before anyone sees the segment names. It prevents choosing k for the story.

### 7. Name from evidence, explain with rules
Name segments from centroid rules, then check the names against data not used for naming (e.g. hourly curves). Fit a
shallow decision tree to the cluster labels: if it reproduces most assignments with a few readable splits, the
segmentation can be explained to a manager and implemented without the model.

### 8. Clusters of whom? Representativeness
A segmentation describes the population in the data. If the data covers one channel, one vendor or one market,
say so and quantify the gap.

### 9. Clusters drift
Re-score new periods with the fitted centroids and track the share of members that switch. A jump is an alarm, but
check the data supply (new vendor, new system, schema change) before reading it as real behaviour.

### 10. Use segments for fair comparisons, not causal claims
Segments make like-for-like comparisons possible (compare zones within one archetype). They do not make the comparison
causal; say what design would.

---

# 5️⃣ Real-World Use Cases and Business Value

| Industry | Clustering of | Decision it supports | Business value |
|---|---|---|---|
| Retail / e-commerce | Customers (RFM, category mix, channel) | Campaigns, offers, loyalty tiers | Higher conversion and retention per marketing dollar |
| Retail | Stores | Assortment, staffing, format | Right product in the right store; less overstock |
| Banking | Customers and transaction behaviour | Product design, risk cohorts, collections strategy | Better cross-sell; earlier risk intervention |
| Telco | Cells and subscribers | Capacity planning, tailored plans | Capex focused where load is; lower churn |
| Mobility & logistics | Zones, stops, routes | Fleet positioning, depots, charger sites, pricing zones | Less empty driving; better asset placement |
| Manufacturing | Machines and operating regimes | Maintenance policy per regime | Fewer unplanned stops; regime-specific thresholds |
| Healthcare | Patients, care pathways | Care programs, trial cohorts | Targeted interventions; better outcomes per cost |
| Real estate & cities | Neighbourhoods | Investment, zoning, service planning | Evidence-based allocation of budget |

---

# 6️⃣ Featured Case Study: Urban Mobility Geospatial Clustering

📂 **Full case study:** [`urban-mobility-geospatial-clustering`](urban-mobility-geospatial-clustering/) ·
[Executive summary](urban-mobility-geospatial-clustering/reports/executive_summary.md) ·
[Model card](urban-mobility-geospatial-clustering/reports/model_card.md) ·
[Slides (PDF)](urban-mobility-geospatial-clustering/reports/executive_summary_deck.pdf) /
[PPTX](urban-mobility-geospatial-clustering/reports/executive_summary_deck.pptx)

<p align="center"><img src="urban-mobility-geospatial-clustering/outputs/figures/19_archetype_map.png" width="65%"></p>

**Question:** can unsupervised learning find mobility archetypes of NYC taxi zones that are real, stable and useful?

**Data:** 41.8 M official NYC TLC yellow and green taxi trips (2024) → 39.7 M after 6 quality rules; Q1 2025 for
monitoring; 20 M Uber / Lyft trips to measure representativeness. Only zone-level aggregates are stored.

### Each concept, applied

| Concept | In this project |
|---|---|
| Distance is the model | 15 behavioural features, clipped to 1st–99th percentile and standardised; PCA used to read the axes |
| Do clusters exist? | DBSCAN / HDBSCAN: at most 2 dense groups with up to 60 % noise → a continuum, segments reported with distances |
| Metric bias | Silhouette would pick k = 2; it is reported, not used to decide |
| Compare families | K-Means, Ward, Gaussian mixture, spatially constrained Ward, DBSCAN, HDBSCAN for k = 2…10 |
| Pre-written rule | In `src/pipeline.py`: largest k with bootstrap ARI ≥ 0.75 and p10 ≥ 0.70 → **k = 5** (k = 6 missed by 0.001, kept as next candidate) |
| Stability | Bootstrap ARI **0.81**; H1 vs H2 **0.89**; **94 %** monthly consistency; seeds 0.89–1.00; thresholds 0.90–0.94 |
| Held-out property | No coordinates in the inputs; same-archetype neighbours 74 % vs 22 % by chance: **lift 3.4, p = 0.001** |
| Explain with rules | Depth-4 tree reproduces **85 %** of assignments (e.g. trips < 3.7 mi → Manhattan Core) |
| Representativeness | Taxis = 15.8 % of taxi + ride-hail trips; < 2 % in outer-borough archetypes → valid for the taxi market only |
| Drift | Q1 2025: 40 % of airport-catchment zones switched per month (4 % in 2024), traced to one vendor's +291 % to +522 % growth |
| Fair comparison | Congestion pricing: +11.0 % inside vs +6.4 % outside within the Manhattan Core; descriptive, not causal |

### Five archetypes

| Archetype | Zones | Taxi trips | Signature |
|---|---:|---:|---|
| 🟦 Manhattan Core | 45 | 83.9 % | Very high volume, 2.6 mi trips, 94 % stay in Manhattan |
| 🟧 Gateways & Pick-up Hubs | 28 | 9.5 % | JFK, LaGuardia, Financial District; evening-rush pick-ups |
| 🟪 Inner-Ring Neighbourhoods | 46 | 4.8 % | Net arrivals; 32 % night share; weekends 25 % busier |
| 🟩 Outer-Borough Residential | 70 | 1.2 % | Morning departures, 9.8 mi trips |
| 🟥 Airport Catchment | 37 | 0.6 % | 46 % of trips to / from an airport |

### Value for the organisation
- **Dispatch:** a 5 × 24 archetype-by-hour table replaces 263 zone-level rules.
- **Data quality:** the monitor caught a vendor-driven supply change before it was mistaken for a demand shift.
- **Policy analysis:** like-for-like comparisons inside an archetype, with the limits stated.

---

# 🧠 Clustering Checklist

- [ ] Unit, time window and decision defined; low-activity rows handled explicitly
- [ ] Features transformed, clipped and scaled; no single group dominates
- [ ] Structure tested (density methods, reference distribution)
- [ ] Several algorithm families and k values compared
- [ ] Selection rule written before profiling
- [ ] Stability: bootstrap, time, seeds, thresholds, feature ablation
- [ ] A held-out property recovered, with a permutation test
- [ ] Segments named from evidence and explained by a shallow tree
- [ ] Representativeness and limitations stated
- [ ] New periods scored and segment switching monitored

---

# 👨‍💻 Author

## Annisa Utama Berliana

Data scientist focused on turning machine learning into decisions a business can trust.

See also: [Dimensionality Reduction](../dimensionality_reduction/) · [Unsupervised Learning overview](../) ·
[Supervised Learning](../../supervised-learning/)
