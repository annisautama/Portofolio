# 🔭 Dimensionality Reduction

### Compressing many signals into a few that still carry what matters, and knowing when they stop doing so.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-PCA_%7C_LDA-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![UMAP](https://img.shields.io/badge/UMAP-Manifold_Learning-5A2D82?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-Autoencoders-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployment-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

---

Dimensionality reduction maps data with many correlated features into a much smaller space that keeps the structure
you care about. It is used to **see** high-dimensional data, **compress** it for faster and cheaper models,
**denoise** it, **discover** latent factors, and **monitor** it: when new data no longer fits the learned space,
something has changed.

The common mistake is to treat it as a visualisation step judged by how good the picture looks. A senior approach asks
three harder questions: *what must the representation preserve, how do we measure that, and does it still hold on
data from later than the fit?*

← Back to the [Unsupervised Learning overview](../)

---

# 1️⃣ Why Reduce Dimensions?

| Goal | What it gives the business | Typical method |
|---|---|---|
| **Compression** | Smaller models, faster inference, cheaper storage and hardware | PCA, autoencoder, feature selection |
| **Visualisation** | Humans can see groups, outliers, drift | UMAP, t-SNE, PCA |
| **Denoising** | Keeps signal, drops noise and redundancy | PCA, denoising autoencoders |
| **Latent factors** | Interpretable drivers (e.g. "concentration" vs "gas identity") | PCA, Factor Analysis, ICA, NMF |
| **Representation for downstream models** | Better clustering, search and classification | Autoencoders, contrastive embeddings, LDA (supervised) |
| **Monitoring** | Label-free alarm when data leaves the known space | PCA / autoencoder reconstruction error |

---

# 2️⃣ Choosing the Method

| Method | Type | Preserves | Strengths | Limits |
|---|---|---|---|---|
| **PCA** | Linear | Global variance | Fast, deterministic, interpretable loadings, invertible → reconstruction error | Variance ≠ signal; linear only |
| **Factor Analysis / ICA / NMF** | Linear (latent models) | Shared factors / independent sources / additive parts | Interpretable components | Assumptions on noise and sign |
| **LDA** | Linear, supervised | Class separation | At most C−1 dims, excellent class separation | Needs labels; same drift fragility |
| **t-SNE** | Nonlinear, neighbour-based | Local neighbourhoods | Very clear local clusters | No out-of-sample transform; global layout meaningless |
| **UMAP** | Nonlinear, graph-based | Local + some global structure | Fast, can transform new points, good for exploration | Seed- and hyperparameter-dependent; island sizes and gaps not meaningful |
| **Autoencoder** | Nonlinear, learned | Whatever minimises reconstruction loss | Flexible, scales, any data type | Needs tuning; extrapolates badly outside training distribution |
| **Feature / sensor selection** | Subset | Original, physical features | Cheapest deployment, fully interpretable | Combinatorial search; needs a downstream metric |

---

# 3️⃣ How to Evaluate a Representation (Beyond the Picture)

| Criterion | Metric | Question it answers |
|---|---|---|
| **Information kept** | Explained variance, reconstruction MSE (on hold-out) | How much of the input can be rebuilt? |
| **Neighbourhoods kept** | Trustworthiness, continuity, k-NN overlap | Are close points still close, and no false neighbours introduced? |
| **Structure kept** | Clustering ARI against known properties (class, concentration, time) | Does the latent space organise data by what matters, or by nuisance? |
| **Usefulness** | Downstream F1 / error with the same classifier, and inference time | Does a model on the compressed space perform as well, and faster? |
| **Stability** | Seed-to-seed agreement, fit on one period and score another | Is the representation an artefact of a seed or a period? |
| **Robustness in time** | Reconstruction error and downstream score on later data | Does it still work after the world changes? |

---

# 4️⃣ Advanced Concepts That Matter in Practice

### 1. Variance is not signal
PCA keeps the directions with the most variance. If the largest source of variance is a nuisance (concentration,
brightness, customer size), the signal you need may sit in a small component. Always check what each component
correlates with, and compare against a supervised reference such as LDA.

### 2. Choose the number of dimensions by the downstream task, not the elbow
Plot downstream performance against dimension. The "95 % of variance" rule is a starting point; it can be too many or
too few.

### 3. Transforms and scaling define the geometry
Heavy-tailed sensor or count data needs `log` / `asinh` and standardisation. Fit transforms on the fitting period only,
and choose them with validation on that period.

### 4. Manifold maps are for exploration
UMAP and t-SNE maps are persuasive and fragile. Quantify neighbourhood preservation, repeat with several seeds, and
never read distances between islands or island sizes as meaningful.

### 5. Nonlinear is not automatically better
An autoencoder can reconstruct training-period data better than PCA and still fail worst once data drifts, because it
extrapolates poorly. Evaluate outside the training distribution before choosing.

### 6. Evaluate in time
Random cross-validation measures interpolation. For any device, sensor, customer or market that changes, fit on an early
period and score later ones, the way it will be used in production.

### 7. Reconstruction error is a free drift monitor
If new data cannot be reconstructed from the learned space, it does not look like the training data. That is a
label-free alarm, often better than the classifier's own confidence. Calibrate its threshold against real performance
drops before deploying.

### 8. Compression can remove what you need later
Directions with little variance today can carry the signal after drift. Before shipping a compressed model, check how
well it **recovers** after recalibration, not only how well it performs on day one.

### 9. Sometimes the best reduction is fewer physical inputs
Selecting a subset of sensors or features keeps interpretability and cuts hardware and data cost. Evaluate subsets with
the same downstream and drift tests.

---

# 5️⃣ Real-World Use Cases and Business Value

| Industry | Use case | Business value |
|---|---|---|
| Manufacturing & IoT | Compress hundreds of correlated sensors into health indicators; reconstruction-error monitoring | Early fault and drift detection; fewer sensors to buy and maintain |
| Chemical / environmental sensing | Electronic noses, gas detection, air quality | Cheaper devices; recalibrate only when the monitor says so |
| Finance | PCA of yield curves and returns; factor models | Risk decomposition, hedging, portfolio construction |
| Retail / marketing | Embeddings of products and customers | Recommendations, similar-item search, segmentation on embeddings |
| Healthcare & genomics | Reduce thousands of genes or imaging features | Patient sub-typing, faster research, visual QA of data |
| Computer vision & NLP | Learned embeddings | Semantic search, deduplication, clustering of documents and images |
| Data platforms / MLOps | Monitoring input distributions in a reduced space | Detect silent model degradation before business KPIs move |

---

# 6️⃣ Featured Case Study: SensorLens

📂 **Full case study:** [`sensorlens`](sensorlens/) ·
[Executive summary](sensorlens/reports/executive_summary.md) ·
[Model card](sensorlens/reports/model_card.md) ·
[Slides (PDF)](sensorlens/reports/executive_summary_deck.pdf) / [PPTX](sensorlens/reports/executive_summary_deck.pptx)

![Final comparison](sensorlens/outputs/figures/27_final_comparison.png)

**Question:** can a 128-dimensional chemical-sensor representation be compressed while keeping gas identity, cluster
structure and downstream accuracy, and can the latent space expose sensor drift?

**Data:** UCI Gas Sensor Array Drift dataset: 13,910 measurements, 16 metal-oxide sensors × 8 features = 128, six gases,
36 months in 10 batches. Fitted on calibration data (batches 1–2, months 1–10), evaluated on each later batch.

### Each concept, applied

| Concept | In this project |
|---|---|
| Variance ≠ signal | PC1 (57 %) is **concentration** (ρ = 0.76 with log ppmv); gas identity is PC2 (23 %). 4 PCs hold 89 % variance but give F1 0.92; 5 LDA dims give 0.99 |
| Dimension by task | 7 PCs = 95 % variance; **8 PCs keep calibration-day F1 at 0.983** vs 0.991 with all 128 (16× smaller) |
| Scaling chosen honestly | `asinh` + standardisation chosen on calibration CV; a scaler that looked better on later batches was not allowed to influence the choice |
| Numbers, not pictures | Trustworthiness and 10-NN overlap: PCA 0.999 / 0.91, autoencoder 0.979 / 0.69, UMAP 0.957 / 0.66 |
| Nonlinear ≠ better | Autoencoder: best gas clusters (ARI **0.57** vs 0.29 for PCA) and 5× lower median reconstruction error, but **2.5× worse** than PCA after drift |
| Evaluate in time | Random CV F1 **0.99**; train months 1–10, test 11–36: **0.58** (worst batch 0.32). Dimensionality is not the bottleneck; **drift is** |
| UMAP for exploration | A 10-NN vote in the UMAP map predicts the batch with 94 % accuracy: drift made visible |
| Reconstruction monitor | PCA reconstruction ratio tracks real F1 (Spearman −0.56); classifier confidence does not (−0.19, n.s.). Alarm at ratio ≥ 3 catches **92 %** of drops below F1 0.80 |
| Compression vs recovery | With 10 labels per gas: full features recover to **0.94**, PCA-8 0.77, UMAP 0.52, autoencoder 0.33 |
| Fewer physical inputs | **4 of 16 sensors** reach 0.985 on calibration data and 0.91 after drift with recalibration (all 16: 0.94) |

### Recommendation delivered

| Decision | Evidence |
|---|---|
| Ship the full-feature classifier, not a compressed one | Same day-one accuracy; recovers to 0.94 vs 0.77 after recalibration |
| Ship the PCA reconstruction monitor; recalibrate at ratio ≥ 3 | Catches 92 % of F1 drops below 0.80 without any labels |
| Recalibrate with a 10-samples-per-gas top-up | F1 0.58 → 0.94 for about 56 labels per period; relabelling a whole batch gives only 0.74 |
| Pilot a 4-sensor array | 0.91 vs 0.94 after recalibration with a quarter of the sensors |

### Value for the organisation
- **Lower operating cost:** recalibration is triggered by evidence and needs ~10 labelled samples per gas, not a
  full relabelling campaign.
- **Lower hardware cost:** a 4-sensor design is a credible pilot.
- **Lower risk:** a label-free alarm warns before accuracy silently drops, where the model's own confidence would not.

---

# 🧠 Dimensionality Reduction Checklist

- [ ] Purpose stated: compression, visualisation, monitoring or downstream features
- [ ] Transforms and scaling fitted and chosen on the fitting period only
- [ ] Dimension chosen by downstream performance, not explained variance alone
- [ ] Components interpreted (what does each axis correlate with?)
- [ ] Linear baseline (PCA) and supervised reference (LDA) compared with nonlinear methods
- [ ] Neighbourhood preservation, reconstruction and downstream score reported
- [ ] Seed stability checked for UMAP / t-SNE / autoencoders
- [ ] Evaluated on later data; recovery after recalibration compared
- [ ] Reconstruction-error monitor calibrated against real performance drops

---

# 👨‍💻 Author

## Annisa Utama Berliana

Data scientist focused on turning machine learning into decisions a business can trust.

See also: [Clustering](../clustering/) · [Unsupervised Learning overview](../) ·
[Supervised Learning](../../supervised-learning/)
