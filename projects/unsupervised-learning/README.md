# 🧭 Unsupervised Learning

### Finding structure nobody labelled, and proving it is real before anyone acts on it.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Clustering_%7C_PCA-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![UMAP](https://img.shields.io/badge/UMAP-Manifold_Learning-5A2D82?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-Autoencoders-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![GeoPandas](https://img.shields.io/badge/GeoPandas-Geospatial-139C5A?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployment-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

---

Unsupervised learning finds structure in data that has **no answer column**: groups of similar customers, the few
directions that explain a 128-sensor signal, the transactions that do not look like the others, the moment a
data stream stops behaving like it used to.

That freedom is also its danger. A clustering algorithm **always** returns clusters, a projection **always** draws a
picture, and an anomaly detector **always** ranks something first, whether or not the structure exists. There is no
test-set accuracy to tell you that you are wrong. The skill that matters is therefore not running K-Means or UMAP; it
is **designing the evidence** that the structure is real, stable and useful, and turning it into a decision.

This folder shows that discipline on two end-to-end projects with real public data:

| Sub-area | Project | One-line result |
|---|---|---|
| [**Clustering**](clustering/) | [Urban Mobility Geospatial Clustering](clustering/urban-mobility-geospatial-clustering/) | 39.7 M NYC taxi trips → **5 reproducible mobility archetypes** (bootstrap ARI 0.81), never shown a map yet 3.4× spatially coherent |
| [**Dimensionality Reduction**](dimensionality_reduction/) | [SensorLens](dimensionality_reduction/sensorlens/) | 128 sensor features → **8 dimensions** with no loss on calibration day; the real bottleneck is **drift**, caught by a label-free PCA monitor |

---

# 🗺️ Table of Contents

1. [What Is Unsupervised Learning?](#1️⃣-what-is-unsupervised-learning)
2. [The Unsupervised Toolbox](#2️⃣-the-unsupervised-toolbox)
3. [The Unsupervised Learning Workflow](#3️⃣-the-unsupervised-learning-workflow)
4. [Ten Principles for Unsupervised Work You Can Trust](#4️⃣-ten-principles-for-unsupervised-work-you-can-trust)
5. [Real-World Use Cases and Business Value](#5️⃣-real-world-use-cases-and-business-value)
6. [How the Value Is Measured](#6️⃣-how-the-value-is-measured)
7. [Case Studies in This Repository](#7️⃣-case-studies-in-this-repository)
8. [Featured Case Study: Urban Mobility Clustering](#8️⃣-featured-case-study-urban-mobility-clustering)
9. [Unsupervised Learning Playbook](#-unsupervised-learning-playbook)

---

# 1️⃣ What Is Unsupervised Learning?

```text
Supervised:     learn  f(X) → y        from examples where y is known
Unsupervised:   learn  the structure of X itself
                ├── which rows belong together          → clustering / segmentation
                ├── which few directions describe X     → dimensionality reduction / representation learning
                ├── which rows do not fit               → anomaly & novelty detection
                ├── which items occur together          → association rules / co-occurrence
                └── whether X today still looks like X  → drift & distribution monitoring
```

Three questions define every unsupervised problem, and each one is a modelling decision, not a default:

| Question | Why it matters | Typical trap |
|---|---|---|
| **What is one row?** (customer, zone, measurement, session) | The unit decides what a "group" or an "outlier" means | Clustering trips when the decision is about places, or customers when it is about baskets |
| **What does "similar" mean?** (features, scaling, distance) | The algorithm only finds structure *in the space you build* | Unscaled features: the column with the largest units silently defines the clusters |
| **What will someone do with it?** | Decides k, the method and the acceptable error | A beautiful segmentation that maps to no action, no owner and no budget |

---

# 2️⃣ The Unsupervised Toolbox

| Family | Methods | Use it when | Watch out for |
|---|---|---|---|
| **Partitioning** | K-Means, K-Medoids, mini-batch K-Means | You need *k* actionable segments and want to score new data by nearest centroid | Assumes round, similar-size groups; always returns k clusters |
| **Hierarchical** | Ward, average / complete linkage, spatially constrained Ward | You want a tree of segments or contiguous regions | Unstable under resampling; O(n²) memory |
| **Probabilistic** | Gaussian mixtures, latent class models | You need soft membership and elliptical shapes | Many parameters; can be unstable for k > a few |
| **Density-based** | DBSCAN, HDBSCAN, OPTICS | You want to test whether **natural dense groups exist at all**, and to label noise | A continuum shows up as one blob plus "noise" (that is a finding, not a failure) |
| **Linear projection** | PCA, Factor Analysis, ICA, NMF | You need interpretable axes, compression, denoising or a reconstruction-error monitor | Captures variance, not necessarily the signal you care about |
| **Manifold learning** | UMAP, t-SNE, Isomap | You want to *see* nonlinear structure and neighbourhoods | Distances between islands and cluster sizes in the map are not meaningful; seed-dependent |
| **Neural representation** | Autoencoders, contrastive / self-supervised embeddings | Large or complex data where a learned latent space helps downstream tasks | Extrapolates badly outside the training distribution |
| **Anomaly detection** | Isolation Forest, LOF, one-class SVM, reconstruction error | Rare events with few or no labels (fraud, faults, intrusions) | "Unusual" is not the same as "bad"; needs a review loop |
| **Association** | Apriori, FP-Growth | Market-basket and co-occurrence questions | Thousands of rules; support / lift thresholds decide everything |

> A head-of-data view: the toolbox is the easy part. Choosing **which question each method can answer**, and
> refusing to let one method's picture stand as the answer, is the job.

---

# 3️⃣ The Unsupervised Learning Workflow

```text
1. Frame      Which decision will use the structure? Who owns it? What would change their mind?
      │
2. Unit       Choose the row (zone, customer, measurement) and the time window
      │
3. Features   Behaviour, not identity; decide what must NOT be an input (e.g. coordinates)
      │
4. Space      Transform & scale (log / asinh, clipping, standardisation); the distance IS the model
      │
5. Explore    PCA / UMAP to see shape; density methods to ask "are there natural groups?"
      │
6. Fit        Several algorithm families on the same space, across a range of k / parameters
      │
7. Validate   Internal (silhouette, DB) + stability (bootstrap, time split, seeds) + external sense checks
      │
8. Select     Apply a rule written BEFORE looking at the segments
      │
9. Profile    Name segments from evidence; explain membership with simple rules
      │
10. Ship      Score new data, monitor drift, review the segmentation on a schedule
```

---

# 4️⃣ Ten Principles for Unsupervised Work You Can Trust

### 1. Every algorithm returns an answer, so the burden of proof is on you
K-Means on uniform noise still returns k clusters with a respectable-looking silhouette. Before interpreting segments,
ask whether there is structure at all: compare against random or permuted data, and run a density-based method to
see if natural groups exist. In the [urban mobility](clustering/urban-mobility-geospatial-clustering/) project
DBSCAN / HDBSCAN found at most two dense groups with up to 60 % noise, so the five archetypes are reported honestly as
**segments of a continuum**, each zone with its distance to the centroid.

### 2. The feature space is the model
With no labels, the only definition of "similar" is the space you build: which features, which transforms, which
scale, which distance. Clip or transform heavy tails, standardise, and remove features that would make the answer
trivial. Choosing the scaler is a decision that must be validated like any other: SensorLens chose `asinh` +
standardisation on calibration data only, and documented that a different scaler would have looked better on later
data that was not allowed to influence the choice.

### 3. Hold out a property as a test the model can fail
Unsupervised work has no test labels, so manufacture one. Leave a meaningful property **out** of the inputs and
check whether the structure recovers it. The mobility clusters never saw coordinates, yet neighbouring zones share an
archetype **3.4× more often than chance** (permutation p = 0.001). That is far stronger evidence than any silhouette.

### 4. Internal metrics are hints, not verdicts
Silhouette, Davies-Bouldin and Calinski-Harabasz reward round, well-separated blobs. They usually prefer k = 2
(the obvious split), which is rarely the useful answer. Report them, but decide with stability and usefulness.

### 5. Stability is the closest thing to a test set
A segment that changes when you resample the rows, change the seed or fit on a different period is not a finding.
Measure it: bootstrap ARI, independent fits on two time periods, seed and threshold sensitivity, drop-one-feature-group
ablations. Urban mobility: bootstrap ARI 0.81, H1 vs H2 ARI 0.89, 94 % of zones keep their archetype month to month.

### 6. Fix the selection rule before you look at the segments
Choosing k after seeing which segmentation tells the nicest story is the unsupervised version of tuning on the test
set. Write the rule first (e.g. *"largest k with mean bootstrap ARI ≥ 0.75 and 10th percentile ≥ 0.70, no segment
under 10 members"*) and keep the near-misses as candidates for the next review.

### 7. Variance is not the same as signal
PCA keeps the directions with the most variance, which may be the nuisance. In SensorLens PC1 (57 % of variance) is
**concentration**, and gas identity only appears in PC2. 4 PCs hold 89 % of the variance but give F1 0.92, while 5
supervised LDA dimensions give 0.99. Judge a representation by what it must preserve, not by explained variance alone.

### 8. Pictures are for exploration, numbers are for claims
UMAP and t-SNE maps are persuasive and fragile: island sizes and distances are not meaningful, and maps change with
the seed. Quantify what a projection preserves (trustworthiness, k-NN overlap, reconstruction error) and evaluate
the latent space downstream (cluster ARI against known properties, classifier F1).

### 9. Test it in time, the way it will be used
A representation or a segmentation that is only valid on the data it was fitted on is a description, not a product.
Fit on an early period and score later periods. SensorLens: random cross-validation says F1 0.99, training on months
1–10 and testing on months 11–36 says 0.58. **Dimensionality was not the bottleneck; drift was.**

### 10. Name from evidence, explain simply, and say what it is not
Names come after the profiles, not before. A shallow decision tree that reproduces assignments (85 % in the mobility
project) turns a centroid into rules a manager can read. Then state the limits: the taxi archetypes describe the
**taxi** market (15.8 % of taxi + ride-hail trips), and the congestion-pricing comparison is descriptive, not causal.

---

# 5️⃣ Real-World Use Cases and Business Value

| Industry | Unsupervised task | What it does | Business value |
|---|---|---|---|
| **Retail & e-commerce** | Customer segmentation (RFM + behaviour) | Groups customers by how they buy, not by demographics | Targeted campaigns and offers; lower acquisition cost; segment-level pricing |
| **Retail** | Market-basket analysis | Finds products bought together | Cross-sell, store layout, bundle design, higher basket value |
| **Banking & fintech** | Anomaly detection on transactions | Flags behaviour unlike the customer's own history | Fraud caught before chargebacks, including new patterns no label exists for yet |
| **Manufacturing & IoT** | Sensor compression + drift / anomaly monitoring | Reduces hundreds of correlated signals to a few health indicators | Early fault warning, fewer unplanned stops, cheaper sensor hardware, recalibration only when needed |
| **Mobility & logistics** | Geospatial clustering of zones, stops or routes | Discovers hubs, catchments and demand patterns | Fleet positioning, depot and charger location, zone-based pricing and planning |
| **Telco** | Network and usage clustering | Groups cells or subscribers by load and behaviour | Capacity planning, tailored plans, churn-risk cohorts |
| **Cybersecurity** | Log and network-flow anomaly detection | Learns "normal" traffic and surfaces deviations | Detect intrusions without a signature; less analyst triage time |
| **Healthcare & life sciences** | Patient / cell subtyping, embedding of omics data | Finds sub-populations with different biology or care paths | Targeted trials, personalised care pathways, faster research |
| **Media & content** | Embeddings and topic models | Represents items and users in a shared space | Recommendations, cold-start, content tagging at scale |
| **Data platform / MLOps** | Distribution & data-drift monitoring | Detects when input data stops resembling training data | Fewer silent model failures; retraining triggered by evidence, not a calendar |

### The value always comes from one of four levers

| Lever | How unsupervised learning pulls it | Example from this repo |
|---|---|---|
| 🎯 **Focus** | Replace thousands of entities with a handful of actionable groups | 263 taxi zones → 5 archetypes × 24 hours for dispatch guidance |
| 💰 **Cost** | Compress, de-duplicate, buy less, label less | 4 of 16 sensors reach F1 0.91 after drift (all 16: 0.94); 10 labels per gas restore F1 0.58 → 0.94 |
| 🛡️ **Risk** | See problems before labels exist | Label-free PCA monitor catches 92 % of accuracy drops below F1 0.80 |
| 🔍 **Insight** | Make comparisons fair and catch data artefacts | Like-for-like congestion-pricing comparison inside one archetype; a 2025 "demand jump" traced to one data vendor |

---

# 6️⃣ How the Value Is Measured

Unsupervised output is rarely the final product; its value shows up in the decision it feeds. Measure at three levels:

| Level | Question | Evidence |
|---|---|---|
| **Technical** | Is the structure real and stable? | Stability (ARI across bootstrap, time, seeds), held-out property recovery, reconstruction error, neighbourhood preservation |
| **Operational** | Can people use it? | Segments explainable in a few rules, sizes large enough to act on, new data scorable, monitored over time |
| **Business** | Did a decision get better? | A/B test of segment-specific actions vs one-size-fits-all; cost per fault avoided; labels saved; analyst hours saved |

From discovery to production:

```text
Offline discovery  →  Stakeholder review of segments  →  Pilot an action per segment (with control group)
                   →  Productionise scoring + drift monitor  →  Scheduled re-review of the segmentation
```

---

# 7️⃣ Case Studies in This Repository

| Project | Area | Data | Methods | Headline result |
|---|---|---|---|---|
| [**Urban Mobility Geospatial Clustering**](clustering/urban-mobility-geospatial-clustering/) | Clustering | 39.7 M NYC TLC taxi trips (2024), 226 zones | K-Means, Ward, GMM, spatially constrained Ward, DBSCAN, HDBSCAN, PCA, surrogate tree | 5 archetypes, bootstrap ARI 0.81, spatial lift 3.4×, 85 % explained by a depth-4 tree; drift monitor caught a 2025 data-supply change |
| [**SensorLens**](dimensionality_reduction/sensorlens/) | Dimensionality reduction | 13,910 gas-sensor measurements × 128 features, 36 months (UCI) | PCA, UMAP, autoencoder (PyTorch), latent clustering, energy distance, drift monitor | 8 of 128 dims keep F1 0.98; drift drops every model to 0.58; 10 labels/gas → 0.94; label-free alarm catches 92 % of drops |

Each project ships executed notebooks, a `src/` package with tests, a Streamlit dashboard, Docker, an executive
summary, a model card and a slide deck.

---

# 8️⃣ Featured Case Study: Urban Mobility Clustering

📂 **Full case study:** [`clustering/urban-mobility-geospatial-clustering`](clustering/urban-mobility-geospatial-clustering/) ·
[Executive summary](clustering/urban-mobility-geospatial-clustering/reports/executive_summary.md) ·
[Slides (PDF)](clustering/urban-mobility-geospatial-clustering/reports/executive_summary_deck.pdf)

<p align="center"><img src="clustering/urban-mobility-geospatial-clustering/outputs/figures/19_archetype_map.png" width="65%"></p>

### The business problem
A city or fleet operator sees 263 taxi zones and 40 million trips a year. Decisions about where to position vehicles,
how to plan airport supply, and how to evaluate policy cannot be made zone by zone. The question: **can unsupervised
learning find a small number of mobility archetypes that are real, stable and useful?**

### How each principle was applied

| Principle | What was done | Evidence |
|---|---|---|
| Right unit | Clustered **taxi zones**, not trips or passengers; only aggregates stored | Privacy-safe; 35 low-activity zones excluded instead of clustering noise |
| Feature space | 15 behavioural features (intensity, trip profile, time of day, connectivity), clipped and standardised | PCA: PC1 (42 %) = core vs periphery, PC2 (17 %) = night / weekend vs weekday morning |
| Held-out property | **No coordinates** given to the model | Neighbouring zones share an archetype 3.4× more than chance, p = 0.001 |
| Does structure exist? | DBSCAN / HDBSCAN as a test | At most 2 dense groups, up to 60 % noise → reported as a continuum |
| Compare families | K-Means, Ward, GMM, spatial Ward, DBSCAN, HDBSCAN for k = 2…10 | K-Means most reproducible; Ward bootstrap ARI only 0.5–0.6 |
| Rule before results | Largest k with bootstrap ARI ≥ 0.75 and p10 ≥ 0.70 | k = 5 chosen; silhouette alone would pick k = 2; k = 6 missed by 0.001 and kept for next review |
| Stability | Bootstrap, H1 vs H2, monthly, seeds, thresholds, feature-group ablation | ARI 0.81 / 0.89; 94 % monthly consistency; seeds 0.89–1.00 |
| Explainability | Depth-4 decision tree on raw features | Reproduces 85 % of assignments |
| Representativeness | Compared taxi with Uber / Lyft trips | Taxis = 15.8 % overall, < 2 % in outer-borough archetypes → valid for the taxi market only |

### Results: five archetypes

| Archetype | Zones | Taxi trips | Signature |
|---|---:|---:|---|
| 🟦 Manhattan Core | 45 | 83.9 % | Very high volume, short trips, 94 % stay in Manhattan |
| 🟧 Gateways & Pick-up Hubs | 28 | 9.5 % | JFK, LaGuardia, Financial District: evening-rush pick-ups |
| 🟪 Inner-Ring Neighbourhoods | 46 | 4.8 % | Net arrivals, nightlife, busy weekends |
| 🟩 Outer-Borough Residential | 70 | 1.2 % | Morning departures, long trips |
| 🟥 Airport Catchment | 37 | 0.6 % | 46 % of trips to or from an airport |

### Value for the organisation
- **Simpler operations:** dispatch guidance becomes a 5 archetypes × 24 hours table instead of 263 zones; the gateway
  share of pick-ups swings from 8 % at 08:00 to 19 % at midnight.
- **Monitoring that caught a data problem:** monthly re-scoring flagged 40 % of airport-catchment zones switching in Q1
  2025 (4 % in 2024). The cause was one vendor's pick-ups growing +291 % to +522 %: a supply change, not a demand change.
  Without the check this would have been reported as a demand shift.
- **Fair policy comparison:** within the Manhattan Core, taxi pick-ups grew +11.0 % inside the congestion-pricing zone
  vs +6.4 % outside: no sign of a drop, stated as descriptive rather than causal.

The second case study, [**SensorLens**](dimensionality_reduction/sensorlens/), applies the same discipline to
dimensionality reduction and drift; see the [dimensionality reduction overview](dimensionality_reduction/).

---

# 🧠 Unsupervised Learning Playbook

- [ ] The decision, its owner and the action per segment / alert are written down
- [ ] Unit of analysis and time window chosen on purpose; low-information rows handled explicitly
- [ ] Features describe behaviour; anything that would make the answer trivial is left out and used as a test
- [ ] Transforms and scaling chosen on the fitting data only
- [ ] "Is there structure at all?" checked (density methods, permuted / random baseline)
- [ ] Several algorithm families compared on the same space
- [ ] Selection rule written before looking at the segments
- [ ] Stability measured: bootstrap, time split, seeds, thresholds, feature ablation
- [ ] Projections judged by numbers (trustworthiness, k-NN overlap, reconstruction, downstream score), not pictures
- [ ] Evaluated forward in time, the way it will be used
- [ ] Segments named after profiling and explained by simple rules
- [ ] Representativeness and limitations stated; no causal claims from descriptive structure
- [ ] Scoring of new data and a drift monitor shipped, with a scheduled review

---

# 🧰 Tech Stack

| Area | Tools |
|---|---|
| Data | Python, Pandas, NumPy, PyArrow |
| Clustering | Scikit-learn (K-Means, Agglomerative, GaussianMixture, DBSCAN, HDBSCAN), SciPy |
| Dimensionality reduction | Scikit-learn (PCA, LDA), UMAP (umap-learn), PyTorch autoencoders |
| Geospatial | GeoPandas, Shapely, Folium |
| Visualisation | Matplotlib, Folium |
| Deployment | Streamlit, Docker, pytest, nbconvert (executed notebooks) |

---

# 👨‍💻 Author

## Annisa Utama Berliana

Data scientist focused on turning machine learning into decisions a business can trust: clear framing, honest
validation, and measurable impact.

---

## ⭐ If You Find This Interesting

Start with the [Urban Mobility executive summary](clustering/urban-mobility-geospatial-clustering/reports/executive_summary.md)
or the [SensorLens executive summary](dimensionality_reduction/sensorlens/reports/executive_summary.md), and see the
[supervised learning overview](../supervised-learning/) for the other half of the portfolio.
