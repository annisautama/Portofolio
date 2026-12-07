# SensorLens

### Understanding High-Dimensional Sensor Data Through Representation Learning

SensorLens is an end-to-end machine learning project for analysing high-dimensional chemical sensor data using
dimensionality reduction, representation learning, clustering and sensor drift analysis.

It asks whether a 128-dimensional sensor representation can be compressed into a much smaller latent space while
keeping the structure that matters: gas identity, sensor response patterns, cluster structure, temporal drift and
downstream classification performance.

> **The answer in one line:** on the day the device is calibrated, 8 of 128 dimensions are enough (macro F1 0.98 vs
> 0.99). Months later, every model, compressed or not, falls to about 0.58 because the sensors drift. **Dimensionality is
> not the bottleneck; drift is.** Ten fresh labelled samples per gas bring the full-feature model back to 0.94, and a
> label-free PCA monitor says when they are needed.

**Deliverables:** [executive summary](reports/executive_summary.md) ·
[slide deck (PDF)](reports/executive_summary_deck.pdf) / [PPTX](reports/executive_summary_deck.pptx) ·
[model card](reports/model_card.md) · [final metrics](reports/final_metrics.json) · [10 notebooks](notebooks/) ·
[dashboard](app/streamlit_app.py)

---

## Key Results

| | Result |
|---|---|
| **Evaluation trap** | Random cross-validation says macro F1 **0.99**. Training on months 1-10 and testing on months 11-36 gives **0.58** (worst batch 0.32). Random CV only measures interpolation. |
| **Compression** | 7 principal components hold 95 % of the variance; **8 PCs keep calibration-day F1 at 0.983** (vs 0.991 with 128 features), a 16x reduction. |
| **What the variance is** | PC1 (57 % of variance) is **concentration** (rho = 0.76 with log ppmv); PC2 (23 %) is **gas identity** (92 % of its variance explained by gas). |
| **Nonlinear methods** | The autoencoder gives the most gas-aligned clusters (ARI **0.57** vs 0.29 for PCA) and 5x lower median reconstruction error. After drift its reconstruction error is **2.5x worse** than PCA's. UMAP reveals drift: a 10-NN vote in the map predicts the batch with 94 % accuracy. |
| **Recalibration** | Calibration data + **10 labelled samples per gas** from the new period: F1 **0.58 → 0.94** (worst batch 0.85). Relabelling a whole previous batch: 0.74. Label-free re-standardisation: 0.62. |
| **Compression vs recalibration** | With the same 10 labels per gas, 8-D PCA recovers to 0.77, UMAP 0.52, autoencoder 0.33: compression discards the directions that carry the gas signal after drift. |
| **Drift alarm without labels** | PCA reconstruction ratio tracks real F1 (Spearman **-0.56**, 45 train/test pairs); classifier confidence does not (-0.19, n.s.). Alarm at ratio ≥ 3 catches 92 % of drops below F1 0.80. |
| **Cheaper hardware** | **4 of 16 sensors** reach 0.985 on calibration data and **0.91** after drift with top-up recalibration (all 16: 0.94). |

![Final comparison](outputs/figures/27_final_comparison.png)

---

## Why this project?

High-dimensional sensor systems often contain strongly correlated and redundant measurements. In this array 38 % of
feature pairs correlate above |r| = 0.7 and eight of the 16 sensors form a single redundant family.

The challenge is not simply to reduce the number of features. The real questions are:

* How much information can be retained after compression?
* Does the latent representation preserve class structure?
* Are nonlinear methods better at revealing hidden structure?
* Is the learned representation stable across temporal batches?
* Can dimensionality reduction improve downstream machine learning efficiency?
* Can latent-space analysis reveal sensor drift?

SensorLens treats dimensionality reduction as an analytical problem rather than a visualisation-only technique. Every
claim is checked on later months than the model was fitted on, the way a deployed device would be judged.

## Dataset

This project uses the **Gas Sensor Array Drift Dataset at Different Concentrations** from the UCI Machine Learning
Repository (Vergara et al., 2012).

| Property | Value |
|---|---|
| Measurements | 13,910 |
| Features | 128 (16 metal-oxide sensors x 8 features) |
| Gases | 6: ethanol, ethylene, ammonia, acetaldehyde, acetone, toluene |
| Concentrations | 1-1,000 ppmv, 32-47 distinct levels per gas |
| Time | 36 months, grouped into 10 batches |
| Quality | no missing values, no duplicates; 12 % of measurements have an extreme value (kept, as real high-concentration responses) |

Each observation contains eight features for each of the sixteen sensors: the steady-state resistance change `dR`, its
normalised version, and exponential moving averages (alpha = 0.001, 0.01, 0.1) of the rising and decaying part of the
response.

Source: UCI Machine Learning Repository · DOI [10.24432/C5MK6M](https://doi.org/10.24432/C5MK6M) ·
[dataset page](https://archive.ics.uci.edu/dataset/270/gas+sensor+array+drift+dataset+at+different+concentrations) ·
licence CC BY 4.0

![Batches](outputs/figures/01_batch_composition.png)

## Research Question

*Can dimensionality reduction reveal stable and interpretable structure in high-dimensional chemical sensor data while
preserving information useful for gas discrimination and exposing temporal sensor drift?*

**Answer:** it reveals interpretable structure (concentration and gas are the two dominant axes) and it exposes drift,
both visually (UMAP) and as a label-free alarm (PCA reconstruction ratio). It preserves gas information **only within
the calibration period**. No representation, linear or nonlinear, is stable across 36 months, so the production
model should keep the full features and be recalibrated on a schedule set by the monitor.

## Methods

SensorLens compares three representation-learning strategies at the same 8-dimensional bottleneck, against the
original 128 features and a supervised LDA reference. All are fitted on calibration data only (80 % of batches 1-2).

### PCA

Principal Component Analysis provides the linear baseline: explained variance, loading structure, reconstruction
error, downstream classification, and the drift monitor.

![PCA trade-off](outputs/figures/10_pca_dimension_tradeoff.png)

### UMAP

Uniform Manifold Approximation and Projection is used to investigate nonlinear structure: local neighbourhood
preservation (trustworthiness, continuity, 10-NN overlap) over a hyperparameter grid, class and batch structure, and
stability across random seeds.

![UMAP over all batches](outputs/figures/12_umap_all_batches.png)

### Autoencoder

A neural autoencoder (PyTorch) learns a nonlinear compressed representation.

```
128 → 64 → 32 → 16 → 8 → 16 → 32 → 64 → 128      GELU, AdamW, MSE, cosine learning-rate decay, 1,500 epochs
```

The 8-dimensional bottleneck becomes the learned latent representation. Early stopping on a small validation split
was tried first and stopped too early (the validation loss is dominated by a few extreme measurements). The final
model trains for a fixed schedule, and its seed stability is reported.

## Experimental Design

```
Experiment 1   Data understanding          batches, gases, concentrations, feature anatomy
      ↓
Experiment 2   Data quality & EDA          completeness, skew, redundancy, concentration vs gas signal
      ↓
Experiment 3   Preprocessing               scaler chosen on calibration data; evaluation protocol fixed
      ↓
Experiment 4   PCA                         variance, loadings, reconstruction, F1 vs dimension
      ↓
Experiment 5   UMAP                        hyperparameters, neighbourhoods, seeds, drift structure
      ↓
Experiment 6   Autoencoder                 training, reconstruction vs PCA, seed stability, latent meaning
      ↓
Experiment 7   Latent clustering           do clusters follow gas, concentration or batch?
      ↓
Experiment 8   Sensor drift                batch distances, centroid drift, per-sensor drift, label-free monitor
      ↓
Experiment 9   Downstream evaluation       5 representations x 3 classifiers; recalibration; sensor subsets
      ↓
Experiment 10  Final comparison            scorecard, answers to Q1-Q6, deployment artifacts
```

**Three decisions fixed before looking at deployment results:**

1. **Evaluation protocol.** Fit on the reference period (batches 1-2, months 1-10), score each later batch separately.
   Random cross-validation is reported only to show why it misleads.
2. **Scaling.** `asinh` + standardisation, chosen on reference-period cross-validation (0.987 vs 0.985 robust, 0.981
   standard). Plain standardisation would have scored better on later batches (0.64 vs 0.59). That column was not
   used to choose.
3. **Drift alarm threshold.** The highest reconstruction-ratio threshold that still catches 90 % of the F1 < 0.80
   cases, fixed before the deployment model was assembled.

![Evaluation protocols](outputs/figures/07_evaluation_protocols.png)

## Evaluation

Dimensionality reduction is evaluated with multiple criteria, not with pictures alone.

### Representation quality

| Representation | Dims | Recon. MSE, calibration hold-out | Recon. MSE, later batches | Trustworthiness | 10-NN preserved |
|---|---:|---:|---:|---:|---:|
| Original | 128 | - | - | 1.000 | 1.00 |
| PCA | 8 | 0.031 | **0.153** | 0.999 | **0.91** |
| UMAP | 8 | - | - | 0.957 | 0.66 |
| Autoencoder | 8 | **0.026** (median 5x lower than PCA) | 0.387 | 0.979 | 0.69 |

### Cluster quality (K-Means, k = 6, calibration period)

| Representation | Silhouette | Davies-Bouldin | ARI with gas | ARI with concentration level |
|---|---:|---:|---:|---:|
| Original | 0.40 | 0.87 | 0.30 | 0.23 |
| PCA | 0.42 | 0.83 | 0.29 | 0.23 |
| UMAP | **0.54** | **0.73** | 0.35 | 0.09 |
| Autoencoder | 0.37 | 1.13 | **0.57** | 0.11 |

Across all 36 months, ARI with gas drops to 0.17-0.24 for every representation.

### Downstream utility

Logistic regression / RBF SVM / k-NN trained on each representation of the calibration data:

| Representation | Dims | Macro F1, calibration hold-out (LR / best) | Macro F1, batches 3-10 (LR / best) | Batches 3-10, top-up 10 labels per gas |
|---|---:|---:|---:|---:|
| **Original** | 128 | **0.99 / 0.99** | **0.58 / 0.58** | **0.94** |
| PCA | 8 | 0.98 / 0.98 | 0.52 / 0.53 | 0.77 |
| UMAP | 8 | 0.91 / 0.93 | 0.47 / 0.48 | 0.52 |
| Autoencoder | 8 | 0.81 / 0.98 | 0.29 / 0.44 | 0.33 |
| LDA (supervised) | 5 | 0.99 / 0.99 | 0.44 / 0.50 | - |

Accuracy, balanced accuracy and prediction time per sample are in
[`outputs/tables/downstream_results.csv`](outputs/tables/downstream_results.csv).

### Drift analysis

| Signal | Result |
|---|---|
| Batch-to-batch energy distance | Batches 4-5 and 8-9 are furthest from calibration (7.5-8.6); batch 10 (month 36) is closer (3.2). Drift wanders; it does not grow steadily. |
| Centroid movement | Later batches sit 0.7-1.3 within-gas spreads from the calibration centroid (0.2-0.4 inside calibration), in gas-specific directions |
| Per-sensor drift | Sensors s02, s09, s10, s04 drift least (0.41-0.61 z-units); s05, s06, s13, s14 most (0.69-0.73) |
| Label-free monitor | PCA reconstruction ratio: Spearman -0.56 with F1, ROC AUC 0.76 for F1 < 0.80; mean shift: -0.55 / 0.79; classifier confidence: -0.19 / 0.48 |

![Drift](outputs/figures/19_centroid_trajectories.png)

![Monitor](outputs/figures/22_label_free_drift_monitor.png)

## Key Questions

| # | Question | Answer |
|---|---|---|
| **Q1** | How many dimensions are required to preserve most of the variance? | **3 for 80 %, 7 for 95 %, 18 for 99 %.** 8 PCs keep calibration-day F1 within 0.01 of all 128 features. Variance is a poor guide, though: 4 PCs hold 89 % of the variance and give F1 0.92, while 5 supervised LDA dimensions give 0.99. |
| **Q2** | Does nonlinear dimensionality reduction reveal structure that PCA misses? | **Yes.** UMAP separates gases into islands where PCA shows concentration bands, and fitted on all months it shows drift as gas x period islands (batch predictable at 94 %). Its maps depend on the seed (76 % neighbour overlap), so it is used for exploration only. |
| **Q3** | Does the autoencoder produce a useful compact representation? | **For analysis.** It gives the best unsupervised gas clusters (ARI 0.57) and the lowest typical reconstruction error. **Not for deployment:** it extrapolates worst under drift (reconstruction 2.5x PCA's; F1 0.29-0.44). |
| **Q4** | Does compression preserve downstream classification performance? | **Within the calibration period, yes** (PCA-8 0.98 vs 0.99). Across months, no representation does, and compressed ones also recover less after recalibration (0.77 vs 0.94). |
| **Q5** | Does the latent representation remain stable across temporal batches? | **No.** Every representation shows the same gas-specific centroid drift; none is drift-invariant. |
| **Q6** | Which representation is most useful for analysis versus downstream modelling? | **Analysis:** PCA (interpretable axes, drift monitor), UMAP (drift exploration), autoencoder (gas discovery). **Modelling:** the full 128 features, or a 4-sensor subset, with top-up recalibration triggered by the PCA monitor. |

## Recommendation

| Decision | Evidence |
|---|---|
| Ship the **full-feature classifier**, not a compressed one | Same calibration-day accuracy, and recovers to 0.94 vs 0.77 after recalibration |
| Ship a **PCA reconstruction monitor**; recalibrate when the ratio ≥ 3 | Catches 92 % of F1 drops below 0.80; classifier confidence catches none better than chance |
| Make recalibration a **10-samples-per-gas top-up**, keeping the original calibration data | 0.58 → 0.94 for ~56 labels per period; relabelling a whole period gives only 0.74 |
| Pilot a **4-sensor array** (s02, s04, s10, s14) | 0.913 vs 0.941 with all 16 after recalibration, and more robust without it |

![Recalibration](outputs/figures/25_recalibration_label_budget.png)

## Project Structure

```
sensorlens/
│
├── data/
│   ├── raw/                     # batch1.dat ... batch10.dat (downloaded, not committed)
│   ├── processed/               # gas_sensor_drift.parquet (built, not committed)
│   └── README.md
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_quality_and_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_pca_analysis.ipynb
│   ├── 05_umap_analysis.ipynb
│   ├── 06_autoencoder.ipynb
│   ├── 07_latent_clustering.ipynb
│   ├── 08_drift_analysis.ipynb
│   ├── 09_downstream_evaluation.ipynb
│   └── 10_final_comparison.ipynb
│
├── src/
│   ├── config.py                # paths, gas codes, batch months, experiment settings
│   ├── data_loader.py           # UCI download + libsvm parser
│   ├── preprocessing.py         # signed-log scaler, reference split, per-batch standardisation
│   ├── models.py                # PCA / UMAP / autoencoder with one interface
│   ├── evaluation.py            # neighbourhood, cluster and downstream metrics, recalibration
│   ├── drift.py                 # drift monitor, energy distance, centroid drift
│   └── visualization.py
│
├── outputs/
│   ├── figures/                 # 27 figures
│   └── tables/                  # every number in this README
│
├── models/                      # pca8.joblib, umap8.joblib, autoencoder8.pt, sensorlens_deployment.joblib
├── reports/                     # executive summary, model card, slide deck, final_metrics.json
├── app/streamlit_app.py         # drift monitor + results explorer
├── tests/                       # pytest (synthetic data, no download needed)
├── requirements.txt / requirements-app.txt
└── Dockerfile / docker-compose.yml
```

## Reproducibility

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it.

macOS / Linux:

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

Download and parse the dataset (10 MB):

```bash
python -m src.data_loader
```

Start Jupyter:

```bash
jupyter lab
```

Run notebooks sequentially from `01 → 02 → 03 → ... → 10`. All random seeds are fixed (`config.RANDOM_STATE = 42`).
On a 4-core CPU the whole sequence takes about 12 minutes. If BLAS and PyTorch threads compete, set
`OMP_NUM_THREADS=1` before starting Jupyter.

Run the tests and the dashboard:

```bash
pytest -q
```

```bash
streamlit run app/streamlit_app.py
```

or with Docker:

```bash
docker compose up --build
```

## Dataset Setup

`python -m src.data_loader` downloads the archive from UCI and places the batch files inside `data/raw/`:

```
data/raw/
├── batch1.dat
├── ...
└── batch10.dat
```

The dataset is not committed to this repository. Gas codes follow the UCI key (`1` ethanol, `2` ethylene,
`3` ammonia, `4` acetaldehyde, `5` acetone, `6` toluene). The per-batch count table on the UCI page lists the gases in
a different column order. The code key is the one consistent with the concentration ranges in the data (see
notebook 01).

## Main Findings

Results are generated by the notebooks; every number is in [`reports/final_metrics.json`](reports/final_metrics.json).

```
Method          Dimensions    Reconstruction MSE           Macro F1 (logistic regression)
                              calibration / later batches  calibration / later / later + 10 labels per gas
---------------------------------------------------------------------------------------------------------
Original        128            -                           0.99 / 0.58 / 0.94
PCA             8              0.031 / 0.153               0.98 / 0.52 / 0.77
UMAP            8              -                           0.91 / 0.47 / 0.52
Autoencoder     8              0.026 / 0.387               0.81 / 0.29 / 0.33   (RBF SVM: 0.98 / 0.38)
```

1. **Random cross-validation hides a 40-point drop.** 0.99 when months are mixed, 0.58 on later months.
2. **The data is low-dimensional, but its largest axis is the wrong one.** PC1 is concentration, PC2 is gas.
3. **Nonlinear methods are better microscopes and worse foundations.** They show gas and drift structure PCA blurs,
   and they break first when the sensors drift.
4. **Labels beat dimensions.** Ten labelled samples per gas recover more accuracy than any representation choice.
5. **Drift can be detected without labels; not through model confidence.**
6. **The redundancy is in the hardware.** Four sensors carry almost all of the usable signal.

## What this project demonstrates

* Dimensionality reduction (PCA, UMAP, autoencoders) evaluated with quantitative criteria: reconstruction,
  trustworthiness / continuity, neighbourhood preservation, seed stability, downstream utility
* Representation learning with PyTorch, including an honest account of a training choice that did not work
* Unsupervised learning and clustering, compared against several candidate explanations (gas, concentration, time)
* Distribution shift and sensor drift: energy distance, centroid drift, per-sensor attribution
* A label-free monitoring signal, validated against real accuracy and compared with model confidence
* Evaluation design: temporal hold-out instead of random CV, decisions fixed before seeing deployment results
* Decision framing: label budget vs accuracy, hardware reduction, a deployable monitor + recalibration protocol
* Reproducible engineering: tested `src` package, notebooks that regenerate every figure and table, Docker, CI

## Limitations

* The dataset was collected in a controlled laboratory environment, one array, one lab.
* The dataset does not represent every real-world electronic-nose deployment (humidity, temperature, gas mixtures,
  unknown gases).
* Batches are the only time stamp; drift within a batch, and the exact order of measurements, cannot be studied.
* Batch sizes are uneven (161-3,613), so small batches give noisy per-batch scores.
* UMAP is used as an exploratory representation method; its maps depend on the random seed.
* Latent-space visualisation is not proof of physical causality.
* Temporal batch information is used to study distribution shift, not to build a forecasting model.
* Autoencoder representations depend on architecture and optimisation settings; a linear read-out of the latent
  varies between seeds (macro F1 0.81-0.95).
* The "top-up" recalibration assumes reference gases can be presented to the device on demand.
* The 4-sensor subset was selected and evaluated on the same array; it needs a prospective test on new hardware.

## Future Work

* Domain-adversarial or contrastive representations trained to be invariant across batches
* Variational autoencoders with uncertainty estimates for out-of-distribution detection
* Online drift detection with sequential tests (e.g. CUSUM on the reconstruction ratio)
* Active selection of which samples to label during recalibration
* Sensor failure simulation and graceful degradation
* Lightweight edge deployment of the 4-sensor model and monitor
* Representation stability benchmarking on other e-nose datasets

## Citation

Vergara, A. (2012). *Gas Sensor Array Drift Dataset at Different Concentrations.* UCI Machine Learning Repository.
DOI: [10.24432/C5MK6M](https://doi.org/10.24432/C5MK6M)

Vergara, A., Vembu, S., Ayhan, T., Ryan, M. A., Homer, M. L., & Huerta, R. (2012). Chemical gas sensor drift
compensation using classifier ensembles. *Sensors and Actuators B: Chemical*, 166-167, 320-329.

Dataset licence: CC BY 4.0 (UCI).

## Author

**Annisa Utama Berliana**. Built as a machine learning portfolio project focused on high-dimensional representation
learning and sensor intelligence.
