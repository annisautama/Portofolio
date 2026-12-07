# Usage-Based Insurance Driver Risk

### Telematics-Based Driver Risk Classification for Usage-Based Insurance

An end-to-end supervised machine learning project that transforms
driving behavior and contextual telematics data into driver risk
classification for Usage-Based Insurance (UBI) decision support.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-Gradient_Boosting-FFCC00?style=for-the-badge)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-FF6B35?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-13_passing-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

---

## Key Results (leave-one-trip-out: every trip is scored by a model that never saw it)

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

📊 Executive presentation: [slides (PDF)](reports/executive_summary_deck.pdf) · [PowerPoint (.pptx)](reports/executive_summary_deck.pptx)

📄 Business report: [Executive Summary](reports/executive_summary.md) · [Model Card](reports/model_card.md)

---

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

## Project Structure

```text
usage-based-insurance-driver-risk/
├── README.md
├── requirements.txt · requirements-app.txt · setup.py
├── Dockerfile · docker-compose.yml
├── data/README.md                 # source + download instructions (raw data not redistributed)
├── scripts/download_data.py       # fetches POLIDriving at a pinned commit
├── notebooks/
│   ├── 01_data_ingestion
│   ├── 02_data_quality
│   ├── 03_eda_driver_behavior
│   ├── 04_feature_engineering
│   ├── 05_temporal_dataset
│   ├── 06_baseline_models
│   ├── 07_model_comparison
│   ├── 08_hyperparameter_tuning
│   ├── 09_probability_calibration
│   ├── 10_threshold_risk_segmentation
│   ├── 11_model_explainability
│   └── 12_final_evaluation
├── src/
│   ├── config.py           # source pin, features, risk classes, cost matrix
│   ├── data_loader.py      # download, trip assembly, duplicate detection, validation
│   ├── features.py         # causal telematics features
│   ├── preprocessing.py    # leave-one-trip-out splitter
│   ├── models.py           # 8 model families
│   ├── train.py            # comparison, tuning, calibration tests, final fit
│   ├── evaluate.py         # multiclass, ordinal and trip-level metrics
│   ├── risk.py             # cost-aware decisions and UBI tiers
│   └── predict.py          # risk card API used by the app
├── models/
│   ├── tuned_catboost.joblib
│   └── final_model.joblib
├── reports/
│   ├── executive_summary.md · executive_summary_deck.pptx · executive_summary_deck.pdf
│   ├── model_card.md · final_metrics.json · model_comparison.csv · ...
│   └── figures/            # 13 figures
├── app/app.py              # Streamlit risk card
└── tests/                  # 13 pytest tests (causality, decisions, prediction contract)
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
| Re-train headless | `python -m src.train` |
| Explore the notebooks | `jupyter notebook` (run 01 → 12) |
| Launch the app | `streamlit run app/app.py` |
| Run tests | `pytest` |
| Docker | `docker compose up --build` → http://localhost:8501 |

> `models/final_model.joblib` was saved with scikit-learn 1.9.1 and CatBoost 1.2.10, which `requirements-app.txt`
> pins. With other versions, re-train with `python -m src.train`.

---

## Limitations

- **4 labeled trips, 3 real drivers.** Every conclusion is drawn from a very small number of independent units.
- **The Very High class is 97 % synthetic.** Very High recall on unseen trips is near zero.
- **Labels are semi-supervised proxies of accident risk**, not insurance claims or crashes.
- **Probabilities are not calibrated for pricing.** Use them for ranking and tiering only.
- **Heart rate and weather drive predictions**, which raises privacy and fairness questions for pricing.
- Data from one city (Quito) and a handful of vehicles.

This is a **proof-of-concept decision-support system**, not a pricing engine.

### Next steps

1. Collect 30+ drivers with claims or incident outcomes and re-run the same leave-one-driver-out protocol.
2. Re-test the behavioural features against outcome-based labels.
3. Fit calibration on held-out drivers before any pricing use.
4. Build a behaviour-only variant for premiums and keep context features for safety alerts.

---

## Author

### Annisa Utama Berliana

`Machine Learning` · `Predictive Analytics` · `Explainable AI` · `MLOps` · `Data-driven Decision Making` · `Agentic AI` · `AI Engineering` · `Deep Learning`
