# Usage-Based Insurance: From Driving Behaviour to Claims-Based Pricing

### Telematics risk models for motor insurance, evaluated like an actuary would and translated to Indonesia's OJK tariff rules

An end-to-end machine learning project in two parts:

* **Part 2 (claims-based pricing, the main study).** On **100,000 insurance policies with claims**, does telematics
  predict claims better than the rating factors insurers already use? How much is it worth for an Indonesian motor insurer
  whose prices are bound by OJK? It replicates three published actuarial studies.
* **Part 1 (driving-risk scoring).** It scores every second of driving on the POLIDriving dataset into a trip risk tier.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Poisson_GLM-4051B5?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-Poisson_%7C_Gamma-02569B?style=for-the-badge)
![CatBoost](https://img.shields.io/badge/CatBoost-Gradient_Boosting-FFCC00?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-FF6B35?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-23_passing-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

---

## ⚡ Key Results (Part 2: 100,000 policies, 5-fold cross-validation grouped by cluster)

| Result | Value |
|---|---:|
| Risk-ranking power (Gini of claim frequency), traditional rating factors | **0.27** |
| Same GLM + telematics (usage + near-miss events) | **0.56** (+0.29, 95 % CI 0.26 to 0.32) |
| Machine learning on top of that (LightGBM, no gender) | **0.58** (+0.025 over the telematics GLM) |
| Claim frequency, riskiest 10 % vs safest 10 % of drivers | **×53** |
| Doubling harsh braking (≥ 13 km/h per second) | **×1.34** expected claims |
| Gender needed? / credit score needed? | **No** (LR test p = 0.40) / almost not (−0.013 Gini without it) |
| Pure premium (frequency × severity), Gini on claim amounts | 0.43 → **0.63** |
| Indonesia: claims ratio of the riskiest 20 % under one flat tariff | **124 %** (safest 20 %: 5 %) |
| Indonesia: coaching what-if, harsh events −20 % in the riskiest quintile | claims **−5.0 %** ≈ **Rp 20 billion** per Rp 1 trillion of premium |

**The headline:** telematics **doubles** an insurer's ability to rank claim risk, and most of the gain comes from the data,
not the algorithm. In Indonesia the OJK tariff band leaves only ±3.8 % of price room, so the value has to come from
**risk selection, loss prevention and underwriting**. An insurer without telematics data becomes the one that keeps the
risky drivers.

📊 Executive presentation (Bahasa Indonesia): [slides (PDF)](reports/executive_summary_deck.pdf) · [PowerPoint (.pptx)](reports/executive_summary_deck.pptx)

📄 Reports: [Ringkasan Eksekutif (Bahasa Indonesia)](reports/ringkasan_eksekutif.md) · [Executive Summary (English)](reports/executive_summary.md) · [Model Card](reports/model_card.md)

---

## 🇮🇩 For Indonesian Motor Insurers

| Your question | What this project shows |
|---|---|
| *Is telematics worth it if OJK fixes our price band?* | Pricing alone moves premiums by at most ±3.8 % and barely changes the claims ratio of the riskiest drivers (124 % → 119 %). The value lies elsewhere. |
| *What happens if a competitor uses it and we do not?* | If half of the safe drivers move to a telematics competitor, our claims ratio rises from 40 % to **49 %** (adverse selection). |
| *Can we reduce claims rather than reprice them?* | Coaching the riskiest 20 % to cut harsh braking and acceleration by 20 % is worth about **Rp 20 billion per year per Rp 1 trillion** of motor premium (a scenario to be tested in a pilot). |
| *We have no credit bureau score. Does it still work?* | Yes: without a credit score the model loses only 0.013 Gini. Telematics carries most of that information. |
| *Can actuaries and OJK read the model?* | The production tariff is a **Poisson GLM tariff card**: every factor is a multiplicative relativity with a confidence interval. |
| *How do we start?* | A 6-12 month **smartphone telematics pilot** with explicit consent under **UU PDP No. 27/2022**, randomised coaching, and a GLM refitted on local claims ([notebook 18](notebooks/18_indonesia_business_case.ipynb)). |

<p align="center"><img src="reports/figures/22_cross_subsidy_quintiles.png" width="48%"> <img src="reports/figures/24_adverse_selection.png" width="48%"></p>

The interactive **tariff card** in the Streamlit app takes a policy and a year of driving (in km), and returns expected
claims, the risk percentile, the rate inside the OJK band and the annual premium in Rupiah. It also includes a coaching what-if.

---

# Part 2 · Claims-Based Telematics Pricing

## Research question and the papers behind it

> *Does telematics improve claim-frequency prediction beyond traditional rating factors, by how much, with which
> model, and what is that worth under Indonesia's regulated tariffs?*

| Paper | What it found | What this project does with it |
|---|---|---|
| **So, Boucher & Valdez (2021)**, *Risks* 9(4):58 | Released a synthetic portfolio of 100,000 policies generated from a real Canadian usage-based insurance portfolio | The dataset (downloaded from the authors' page, SHA-256 verified) |
| **Verbelen, Antonio & Claeskens (2018)**, *JRSS Series C* 67(5) | Telematics improves claim-frequency models and makes gender unnecessary as a rating factor | Traditional vs telematics GLM; likelihood-ratio test for gender |
| **Guillen, Nielsen & Pérez-Marín (2021)**, *Journal of Risk and Insurance* 88(3) | Near-miss events (harsh braking and acceleration) priced inside a Poisson model | Transparent near-miss tariff card |
| **Gao, Wang & Wüthrich (2021)**, *Machine Learning* | Boosting Poisson regression with telematics; classical + telematics is the strongest | LightGBM Poisson and a GLM boosted by LightGBM |
| **Duval, Boucher & Pigeon (2024)**, *ASTIN Bulletin* 54 | Combined actuarial neural networks (CANN) beat log-linear telematics models | The boosted-GLM design (trees learn only what the GLM misses) |

## Dataset

| Property | Value |
|---|---:|
| Policies / policy-years | 100,000 / 86,024 |
| Claims / policies with a claim | 4,494 / 4,272 |
| Claim frequency | 0.0522 per policy-year |
| Traditional rating factors | 10 (age, gender, marital status, car age, car use, credit score, region, territory, declared mileage, years without claims) |
| Usage (pay-as-you-drive) | 16 (measured mileage, share of days driven, day-of-week mix, rush hours, long trips) |
| Behaviour (pay-how-you-drive) | 22 (harsh accelerations and brakes per 1,000 miles at 6-14 mph/s, turn intensity) |

**Data quality:** 408 policies have a claim count but no amount (kept for frequency, excluded from severity).
140 very-low-mileage policies hit a ceiling of 621 events per 1,000 miles; heavy tails are log-transformed.

## The evaluation trap in synthetic insurance data

The portfolio was generated with **SMOTE**, which interpolates new records between real ones. As a result, **72 % of
claimants have another claimant as their nearest neighbour**, against a 4.3 % base rate. With a random split, a test
claimant's synthetic "sibling" sits in the training set, and flexible models can recognise it.

<p align="center"><img src="reports/figures/14_smote_neighbourhoods.png" width="80%"></p>

**Design decision:** every result uses **5-fold cross-validation grouped by 1,000 feature-space clusters** (K-Means,
no labels). A cluster is never split. A nearest-neighbour lookup then "predicts" claims with AUC 0.63 instead of 0.84.

| Same test policies | Telematics GLM, Gini | LightGBM, Gini |
|---|---:|---:|
| Random split | 0.547 | 0.675 |
| **Cluster-grouped split** | **0.543** | **0.576** |

A random split would have made machine learning look far better than the GLM. Kept honest, the gap is small, and the GLM is
almost unaffected by the artefact.

## Models and results

Frequency models use a **Poisson** loss with **log(exposure) as offset**. LightGBM models early-stop on a cluster-grouped
validation split and are rescaled on it so that predicted claims equal observed claims (the actuarial *balance property*).

| Model (out-of-fold, mean ± sd over 5 folds) | Poisson deviance ↓ | Gini ↑ | Predicted / observed |
|---|---:|---:|---:|
| Poisson GLM · traditional factors (actuarial baseline) | 0.3122 ± 0.0109 | 0.265 ± 0.024 | 1.00 |
| LightGBM · traditional factors | 0.3140 ± 0.0118 | 0.254 ± 0.036 | 1.00 |
| LightGBM · + usage (pay-as-you-drive) | 0.2756 ± 0.0116 | 0.541 ± 0.013 | 1.01 |
| Poisson GLM · traditional + usage + near-miss (tariff card) | 0.2712 ± 0.0108 | 0.558 ± 0.022 | 1.00 |
| LightGBM · + behaviour (pay-how-you-drive) | 0.2639 ± 0.0104 | 0.581 ± 0.014 | 1.02 |
| **LightGBM · + behaviour, no gender** ✅ final | 0.2633 ± 0.0106 | 0.584 ± 0.014 | 1.02 |
| LightGBM · Indonesia-feasible (no credit score) | 0.2672 ± 0.0097 | 0.569 ± 0.013 | 1.01 |
| Boosted GLM (LightGBM on top of the telematics GLM) | 0.2639 ± 0.0106 | 0.584 ± 0.016 | 1.02 |

<p align="center"><img src="reports/figures/16_gini_by_data_layer.png" width="48%"> <img src="reports/figures/17_lorenz_curves.png" width="40%"></p>

**Findings**

1. **The data beats the algorithm.** Telematics adds +0.29 Gini to the same GLM. Gradient boosting adds
   +0.025 on top (cluster-bootstrap CI 0.014 to 0.036). Without telematics, LightGBM is not better than the GLM.
2. **Usage (pay-as-you-drive) delivers most of the gain**; near-miss behaviour adds a significant further step.
3. **Gender is not needed**, with or without telematics (p = 0.63 and 0.40; removing it from LightGBM changes Gini by
   +0.002). The final model is the one without gender.
4. **The model is calibrated** in every decile (observed / expected 0.89 to 1.11), and the riskiest decile has ×53 the
   claim frequency of the safest.

<p align="center"><img src="reports/figures/19_calibration_deciles.png" width="48%"> <img src="reports/figures/20_double_lift.png" width="48%"></p>

The double-lift chart shows the traditional tariff is flat where the telematics model sees a 0.1× to 3.2× range in observed frequency.

## Near-miss tariff card (transparent GLM)

| Telematics factor | Relativity | Read as |
|---|---:|---|
| Harsh braking ≥ 13 km/h/s, log(1 + per 1,000 miles) | 1.52 | doubling harsh braking → ×1.34 claims |
| Harsh acceleration, log(1 + per 1,000 miles) | 1.13 | doubling → ×1.09 |
| Measured mileage, log(1 + miles) | 2.07 | doubling mileage → ×1.66 (less than proportional) |
| Share of days driven (0-1) | 2.48 | daily users vs occasional users |
| Share of driving at weekends / morning rush | 0.06 / 0.12 | per 100 % share; these replace part of the mileage effect |

<p align="center"><img src="reports/figures/18_harsh_braking_dose_response.png" width="60%"></p>

## Severity and pure premium

Claim **cost** is much harder to predict than claim **count**: gamma deviance improves from 1.40 (no model) to
1.31 (gamma GLM) and 1.26 (LightGBM). The pure premium (frequency × severity) still ranks claim *amounts*
far better than the traditional tariff: Gini 0.43 → 0.63 (CI of the difference 0.15 to 0.24).

## Indonesia business case

Assumptions are stated in [notebook 18](notebooks/18_indonesia_business_case.ipynb):
* OJK band example 3.82-4.20 % (SEOJK 6/SEOJK.05/2017; verify per category and *wilayah*)
* sum insured Rp 200 million
* losses rescaled so a flat mid-band tariff gives the motor line's ≈ 40 % claims ratio (AAUI, Q3 2025 YTD)
* only relative risk differences are taken from the synthetic Canadian portfolio

| Quintile of telematics risk | 1 (safest) | 2 | 3 | 4 | 5 (riskiest) |
|---|---:|---:|---:|---:|---:|
| Claims ratio, flat tariff | 5 % | 9 % | 20 % | 27 % | 124 % |
| Claims ratio, priced inside the OJK band | 5 % | 9 % | 20 % | 27 % | 119 % |
| Premium change inside the band | -3.8 % | -1.9 % | +0.0 % | +1.9 % | +3.8 % |

<p align="center"><img src="reports/figures/23_within_band_pricing.png" width="60%"></p>

| Safe drivers switching to a telematics competitor | 10 % | 25 % | 50 % |
|---|---:|---:|---:|
| Claims ratio of the insurer **without** telematics (from 40 %) | 41.5 % | 44.3 % | 49.2 % |
| Claims ratio of the telematics insurer's new book | 8.6 % | 6.6 % | 9.7 % |

| Coaching what-if (riskiest 20 % cut harsh events by) | 10 % | 20 % | 30 % |
|---|---:|---:|---:|
| Portfolio claims | −2.4 % | −5.0 % | −7.7 % |
| Claims saved per Rp 1 trillion of motor premium | Rp 10 billion | Rp 20 billion | Rp 31 billion |

---

# Part 1 · Second-by-Second Driving Risk (POLIDriving)

## Part 1 results (leave-one-trip-out: every trip is scored by a model that never saw it)

| Result | Value |
|---|---:|
| Trips ranked in the correct order of risk | **4 of 4** (Spearman = 1.00) |
| Elevated-risk detection (High + Very High), ROC-AUC | **0.925** |
| Multiclass ROC-AUC (one-vs-rest) | **0.917** |
| Macro F1 / Weighted F1 | 0.479 / 0.806 |
| Same model on a *random* split (leaky, for reference) | macro F1 0.97 |
| Final model | Tuned **CatBoost** (class-balanced) on 14 signals |

**The headline:** the model is reliable for **ranking and tiering trips**, which is what UBI needs. It is **not**
reliable at assigning the exact Very High class, for a reason we can show in the data (see Limitations).

All numbers come from the executed notebooks and [`reports/final_metrics.json`](reports/final_metrics.json).


## Five decisions that shaped this project

| # | Decision | Why it matters |
|---|---|---|
| 1 | **Evaluate leave-one-trip-out**, not on a random split | 1 Hz data: neighbouring seconds are near-duplicates. A random split reports macro F1 **0.97**; on unseen trips it is **0.48** |
| 2 | **Quarantined a duplicate trip** | The published `furious_2` trip is an exact copy of `yolanda_1` (4,940 identical seconds and labels) |
| 3 | **Selected by log-loss**, not macro F1 | The decision tree has the best baseline macro F1 but the worst probabilities (log-loss 1.90) |
| 4 | **Shipped without post-hoc calibration** | Isotonic / sigmoid calibration fitted on 2–3 trips made unseen-trip log-loss worse (0.52 → 0.81) |
| 5 | **Cost-aware decision rule** for safety use | Cuts under-estimated elevated-risk seconds from 79 % to 54 % |

---


## Business Problem

Traditional auto insurance relies heavily on historical and
policy-level information.

Usage-Based Insurance (UBI) introduces a different approach:
driver risk can be assessed using observed driving behavior.

This project investigates whether telematics-derived behavioral
features can be used to classify drivers into different risk tiers.

The system is designed as a decision-support prototype for:

- Driver risk segmentation
- UBI analytics
- Safety intervention
- Portfolio risk monitoring
- Insurance underwriting research

The model does NOT automatically determine an insurance premium.

---

## Problem Statement

Given driving behavior and contextual variables:

> Can we classify a driver into an appropriate risk category?

Target:

    0 → Low Risk
    1 → Medium Risk
    2 → High Risk
    3 → Very High Risk

The model scores **every second of driving**. Seconds are then aggregated into a **trip-level UBI risk score**
(0 = always Low, 100 = always Very High) and a **risk tier**.

---

## Business Workflow

    Raw Driving Data (1 Hz: vehicle, driver, weather, road)
            │
            ▼
    Data Validation  ── duplicate trip quarantined, label provenance checked
            │
            ▼
    Second-Level Features (causal, past-only windows)
            │
            ▼
    Leave-One-Trip-Out Evaluation
            │
            ▼
    Supervised Classification (8 model families compared)
            │
            ▼
    Probability Quality Check (calibration tested, not forced)
            │
            ▼
    Trip / Driver Risk Score + Tier
            │
            ▼
    UBI Decision Support

---

## Dataset

The primary dataset is **POLIDriving** (Marcillo et al., *Applied Sciences* 14(14):6300, 2024),
the publicly available driving-risk dataset used in the Distracted Driving Risk Detection Challenge.
It was recorded in Quito, Ecuador, with an OBD-II scanner, GPS and a driver heart-rate monitor, and enriched with
weather and road-safety context. It is sampled once per second.

The dataset contains labeled driving observations across four
risk categories.

| Property | Value |
|---|---:|
| Labeled trips used (after quarantine) | 4 (3 real drivers + 1 synthetic "aggressive" driver) |
| Labeled seconds | 33,319 (≈ 9.3 hours) |
| Unlabeled trips scored by the final model | 3 |
| Class mix | Low 66 % · Medium 26 % · High 6 % · Very High 1.5 % |
| Expert-verified seconds | 1,996 (the remaining labels are semi-supervised) |

This repository treats the dataset as a public driving-risk
dataset for UBI-oriented modeling.

It is NOT proprietary insurance telematics data.

The raw files are **not redistributed** here. `python scripts/download_data.py` fetches the exact files, pinned
to one commit of the authors' repository (see [`data/README.md`](data/README.md)).

### Data quality findings

<p align="center"><img src="reports/figures/01_risk_mix_by_trip.png" width="75%"></p>

1. **Duplicate trip.** `furious_2` is published as a separate synthetic trip but is an exact copy of `yolanda_1`.
   It is quarantined, because it would leak across evaluation folds.
2. **The Very High class is 97 % synthetic.** Almost every Very High second comes from the one synthetic driver.
3. **Labels are semi-supervised.** An expert verified 1,980 seconds; the rest were propagated from those seeds
   using the same 14 raw signals. The target is a **proxy of accident risk**, not observed claims.

---

## Why UBI?

Usage-Based Insurance can use telematics information such as:

- Mileage
- GPS/location
- Driving time
- Speed
- Rapid acceleration
- Hard braking
- Hard cornering
- Other driving behavior

These variables can be transformed into behavioral risk indicators.

<p align="center"><img src="reports/figures/02_signals_by_risk.png" width="90%"></p>

From Low to Very High risk, mean speed doubles (36 → 78 km/h), the driver's heart rate rises from 73 to 104 bpm,
precipitation rises and visibility falls from 12 to 3 km.

---

## Machine Learning Approach

### Models

All models are evaluated **leave-one-trip-out** on the same folds.

| Model | Feature set | Log-loss ↓ | Macro F1 | Elevated-risk AUC | Trip ranking |
|---|---|---:|---:|---:|---:|
| Dummy (prior) | – | 1.080 | 0.199 | – | – |
| Logistic Regression | raw | 1.540 | 0.465 | 0.818 | 1.0 |
| Decision Tree | raw | 1.899 | 0.505 | 0.718 | 0.8 |
| Random Forest | raw | 0.625 | 0.445 | 0.945 | 1.0 |
| HistGradientBoosting | raw | 0.882 | 0.426 | 0.886 | 0.6 |
| XGBoost | raw | 0.785 | 0.406 | 0.858 | 0.8 |
| LightGBM | raw | 0.879 | 0.456 | 0.873 | 0.8 |
| **CatBoost** | raw | **0.573** | 0.467 | 0.896 | **1.0** |
| **CatBoost, tuned** ✅ | raw | **0.522** | **0.479** | **0.925** | **1.0** |

<p align="center"><img src="reports/figures/06_model_comparison.png" width="75%"></p>

**Selection metric: log-loss**, a proper scoring rule. Pricing and expected-cost decisions consume
probabilities, so a model with sharp but wrong probabilities (the decision tree) is unsafe even with a high macro F1.
Tuning (`RandomizedSearchCV`, 15 × 4 folds) improved CatBoost from log-loss 0.573 to 0.522.

---

## Feature Engineering

Two feature sets are compared in a controlled ablation.

**Raw signals (14):** speed, rpm, acceleration, throttle position, engine temperature, engine load, heart rate,
weather code, visibility, precipitation, past accidents at the location, road design speed, accident time context,
and hour of day.

**Engineered telematics features (13), all causal (past-only windows):**

### Speed

- Speed ratio to the road's design speed
- km/h above the design speed
- Mean, maximum and standard deviation of speed (past 30 s)
- Share of seconds speeding (past 60 s)

### Braking

- Harsh braking count (< −1.5 m/s², past 30 s)

### Acceleration

- Harsh acceleration count (> 1.5 m/s², past 30 s)
- Acceleration variability (past 30 s)

### Driving Context

- Night driving flag
- Throttle and rpm variability

### Driver State

- Heart rate relative to the driver's running baseline in the trip

### Result of the ablation

The engineered features give **no consistent gain**. They slightly improve log-loss for four model families,
worsen it for three, and make the best model (CatBoost) clearly worse (0.573 → 0.658). The final model therefore
uses the 14 raw signals.

This is not evidence that speeding or harsh braking are irrelevant to real-world risk. The labels were propagated
from the 14 raw signals, so features outside that set cannot explain the label better.
**Lesson: you cannot feature-engineer your way past the labeling process.** With claims-based labels, these
features are the first thing to re-test.

---

## Important Design Principle

The model must avoid using future information to predict
current or future risk.

Therefore:

    Past driving behavior
            ↓
       Observation Window
            ↓
        Risk Prediction
            ↓
       Future Outcome

This prevents temporal leakage. Every engineered feature uses only past seconds of the same trip, and a unit test
checks it (changing the future must not change any past feature).

At 1 Hz there is a second, larger leak: **neighbouring seconds are near-duplicates**. The label changes in only
4.6 % of consecutive seconds. The evaluation design therefore matters more than any model choice:

<p align="center"><img src="reports/figures/05_split_leakage.png" width="65%"></p>

| Evaluation design (same model) | Macro F1 |
|---|---:|
| Random 5-fold | 0.968 (leaky) |
| Temporal: last 20 % of each trip | 0.566 |
| **Leave-one-trip-out** (used throughout) | **0.426** |

---

## Evaluation

Because this is a multiclass risk classification problem,
accuracy is not the only metric.

Metrics include:

- Macro F1
- Weighted F1
- Precision
- Recall
- Balanced Accuracy
- Multiclass ROC-AUC
- Confusion Matrix
- Calibration

Macro F1 is emphasized because each risk class should be evaluated
independently rather than allowing the majority class to dominate
the evaluation.

### Final results (tuned CatBoost, leave-one-trip-out)

| Metric | All labeled seconds | Expert-verified seconds |
|---|---:|---:|
| Macro F1 | 0.479 | 0.403 |
| Weighted F1 | 0.806 | 0.404 |
| Balanced accuracy | 0.482 | 0.467 |
| Multiclass ROC-AUC | 0.917 | 0.811 |
| Elevated-risk ROC-AUC | 0.925 | 0.922 |
| Ordinal MAE (risk levels) | 0.33 | 0.69 |
| Log-loss | 0.522 | 1.347 |

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Low | 0.925 | 0.896 | 0.910 |
| Medium | 0.642 | 0.768 | 0.699 |
| High | 0.360 | 0.263 | 0.304 |
| Very High | 1.000 | 0.002 | 0.004 |

<p align="center"><img src="reports/figures/13_final_confusion_by_trip.png" width="95%"></p>

**Reading the results.** Ranking works well (AUC ≈ 0.92 on unseen trips). Exact class assignment does not
transfer for Very High: 97 % of Very High seconds come from one synthetic driver, so when that trip is held out the
model has almost no Very High examples to learn from. Elevated risk is still detected, but labelled as High or
Medium. The expert-verified set is balanced (a quarter is Very High), which is why its macro F1 is lower.

---

## Probability Calibration

The model should provide probabilities rather than only a hard
risk label.

Calibration was **tested rather than assumed**. Each calibrator was fitted only on the other trips (nested):

| Variant | Log-loss ↓ | Multiclass AUC |
|---|---:|---:|
| **Uncalibrated (shipped)** | **0.522** | **0.917** |
| Isotonic | 0.814 | 0.737 |
| Sigmoid | 0.759 | 0.657 |

<p align="center"><img src="reports/figures/08_calibration.png" width="85%"></p>

With only three trips to fit each calibrator, the calibration map learns trip-specific risk mixes that do not carry
over. **Decision:** ship the uncalibrated model, use its probabilities for **ranking and tiering**, and make
calibration on a larger driver pool (30+ drivers) a go-live requirement before any pricing use.

### Cost-aware decision rule

Under-estimating risk costs 3× more per level than over-estimating it (illustrative cost matrix in
[`src/config.py`](src/config.py)). Choosing the class with the lowest expected cost instead of the most likely class:

| Rule | Elevated-risk seconds under-estimated | Seconds flagged High+ |
|---|---:|---:|
| Most likely class (argmax) | 79 % | 4.3 % |
| **Minimum expected cost** | **54 %** | 12.5 % |

Recommended for the **safety-intervention** use case, where missing risk is the expensive error.

---

## Driver Risk Segmentation

Seconds are aggregated into a UBI risk score per trip:

| Score | Tier | Suggested action |
|---:|---|---|
| 0–15 | Preferred | Standard monitoring |
| 15–30 | Standard | Monthly feedback report |
| 30–45 | Watch | Coaching nudges, safety alerts |
| 45+ | Intervention | Human review |

<p align="center"><img src="reports/figures/09_trip_scores.png" width="70%"></p>

| Trip | Predicted score (out-of-trip) | Score from labels | Tier (predicted / labels) |
|---|---:|---:|---|
| furious_1 (synthetic aggressive) | 31.9 | 43.7 | Watch / Watch |
| yolanda_1 | 28.7 | 22.5 | Standard / Standard |
| alonso_1 | 17.6 | 7.1 | Standard / Preferred |
| andres_1 | 6.2 | 1.0 | Preferred / Preferred |

The model **orders all four unseen trips correctly** and matches the label-based tier for 3 of 4. It
**compresses the range**: extreme trips are pulled toward the middle. The three unlabeled trips score
15.9 (alonso_2, Standard), 5.1 (alonso_3, Preferred) and 1.3 (pablo_1, Preferred).

---

## Explainability

SHAP is used to investigate:

- Which driving behaviors influence risk predictions?
- Which features contribute to high-risk predictions?
- How does speed affect model output?
- How does harsh braking affect risk?
- Which contextual variables influence predictions?

<p align="center"><img src="reports/figures/10_shap_importance.png" width="48%"> <img src="reports/figures/11_shap_beeswarm_very_high.png" width="48%"></p>

<p align="center"><img src="reports/figures/12_shap_dependence.png" width="95%"></p>

The strongest driver of elevated-risk predictions is the driver's **heart rate**, followed by **visibility**,
**precipitation** and **speed**. Harsh braking and acceleration barely matter, which is consistent with how the
labels were produced.

Two governance points for a real UBI product:

1. **Heart rate is health data.** Defensible for consented real-time safety alerts, not for premiums.
2. **Weather and road context are outside the driver's control.** Pricing would need a fairness review and probably
   a behaviour-only model, keeping context for safety alerts.

SHAP values describe model behavior.

They should not be interpreted as proof that a feature
causes an accident.

---

## Example Output

Actual output of `src.predict.score_trip` for the unlabeled trip `pablo_1`
([notebook 12](notebooks/12_final_evaluation.ipynb)):

    Trip: pablo_1 (138 min, unlabeled)

    UBI risk score: 1.3 / 100
    Tier: PREFERRED

    Time at each risk level:

    Low        96.7%
    Medium      2.8%
    High        0.4%
    Very High   0.1%

    Main contributors to elevated risk:

    - accidents_onsite (+0.17)
    - observation_hour (+0.04)
    - design_speed (+0.03)
    - throttle_position (+0.03)

The Streamlit app shows the same card for any trip, with a risk timeline:

```bash
streamlit run app/app.py
```

---


---

## Project Structure

```text
usage-based-insurance-driver-risk/
├── README.md
├── requirements.txt · requirements-app.txt · setup.py
├── Dockerfile · docker-compose.yml
├── data/README.md                 # both sources + download instructions (raw data not redistributed)
├── scripts/download_data.py       # POLIDriving (pinned commit) + telematics portfolio (SHA-256 checked)
├── notebooks/
│   ├── 01-12                      # Part 1: ingestion ... final evaluation (POLIDriving)
│   ├── 13_claims_data_and_quality
│   ├── 14_actuarial_glm_baseline
│   ├── 15_value_of_telematics
│   ├── 16_near_miss_tariff
│   ├── 17_ml_calibration_severity
│   └── 18_indonesia_business_case
├── src/
│   ├── config.py · data_loader.py · features.py · preprocessing.py · models.py
│   ├── train.py · evaluate.py · risk.py · predict.py        # Part 1
│   └── claims/                                               # Part 2
│       ├── settings.py       # feature groups, GLM formulas, OJK band, market context
│       ├── data.py           # download + checksum, quality flags, cluster-grouped folds
│       ├── features.py       # log transforms, age bands, exposure offset
│       ├── models.py         # Poisson / gamma GLMs, LightGBM with offset + balance, boosted GLM
│       ├── metrics.py        # Poisson deviance, Lorenz / Gini, cluster bootstrap, calibration, double lift
│       ├── tariff.py         # GLM exported as a JSON tariff card
│       ├── pricing_id.py     # OJK band, cross-subsidy, adverse selection, Rupiah impact
│       └── train.py          # the whole study: python -m src.claims.train
├── models/
│   ├── final_model.joblib · tuned_catboost.joblib           # Part 1
│   ├── claims_frequency.joblib                              # Part 2 (GLMs, final LightGBM, severity)
│   └── telematics_tariff_card.json                          # Part 2 tariff card used by the app
├── reports/
│   ├── ringkasan_eksekutif.md · executive_summary.md · executive_summary_deck.pptx / .pdf
│   ├── model_card.md · final_metrics.json · pricing_metrics.json · pricing_cv_folds.csv
│   └── figures/            # 24 figures
├── app/app.py              # Streamlit: trip risk card + telematics tariff card
└── tests/                  # 23 pytest tests
```

---

## Getting Started

```bash
git clone https://github.com/annisautama/Portofolio.git
cd Portofolio/projects/supervised-learning/classification/usage-based-insurance-driver-risk
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py
```

| Task | Command |
|---|---|
| Part 2 study (cross-validation, models, metrics; about 4 minutes) | `python -m src.claims.train` |
| Part 1 re-train | `python -m src.train` |
| Explore the notebooks | `jupyter notebook` (Part 1: 01 → 12, Part 2: 13 → 18 after the Part 2 study) |
| Launch the app | `streamlit run app/app.py` |
| Run tests | `pytest` |
| Docker | `docker compose up --build` → http://localhost:8501 |

> `models/final_model.joblib` was saved with scikit-learn 1.9.1 and CatBoost 1.2.10, which `requirements-app.txt`
> pins. With other versions, re-train with `python -m src.train`. On macOS, LightGBM needs OpenMP (`libomp`).

---

## Limitations

**Part 2**
- The portfolio is **synthetic** (SMOTE + neural network) and **Canadian**. Relative effects transfer more safely than
  levels; Indonesian traffic, vehicle mix (motorcycles) and claim costs differ.
- Telematics and claims are observed in the **same period**. A production tariff must use the previous period's driving.
- The OJK band is **one published example**. The coaching and switching effects are **scenarios**, not causal estimates.
- Likelihood-ratio p-values assume independent policies. The SMOTE structure makes them optimistic, which is why model
  comparisons use the cluster bootstrap.

**Part 1**
- **4 labeled trips, 3 real drivers.** The Very High class is 97 % synthetic, and the labels are proxies of accident
  risk, not claims.
- Probabilities are not calibrated for pricing. Heart rate and weather drive predictions, which raises privacy and
  fairness questions.

---

## References

- So, B., Boucher, J.-P., & Valdez, E. A. (2021). Synthetic Dataset Generation of Driver Telematics. *Risks*, 9(4), 58.
- Verbelen, R., Antonio, K., & Claeskens, G. (2018). Unravelling the predictive power of telematics data in car insurance pricing. *JRSS Series C*, 67(5), 1275-1304.
- Guillen, M., Nielsen, J. P., & Pérez-Marín, A. M. (2021). Near-miss telematics in motor insurance. *Journal of Risk and Insurance*, 88(3), 569-589.
- Gao, G., Wang, H., & Wüthrich, M. V. (2021). Boosting Poisson regression models with telematics car driving data. *Machine Learning*.
- Duval, F., Boucher, J.-P., & Pigeon, M. (2024). Telematics combined actuarial neural networks for cross-sectional and longitudinal claim count data. *ASTIN Bulletin*, 54, 239-262.
- Marcillo, P. et al. (2024). POLIDriving: A Public-Access Driving Dataset for Road Traffic Safety Analysis. *Applied Sciences*, 14(14), 6300.
- Otoritas Jasa Keuangan. SEOJK 6/SEOJK.05/2017 on premium rates for property and motor vehicle insurance.

---

## Author

### Annisa Utama Berliana

`Machine Learning` · `Predictive Analytics` · `Actuarial Modelling` · `Explainable AI` · `MLOps` · `Data-driven Decision Making` · `Agentic AI` · `AI Engineering` · `Deep Learning`
