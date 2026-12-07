# ☁️ Cloud Cost Forecasting

End-to-end machine learning system for forecasting cloud infrastructure costs, detecting unusual spending, and estimating future cost uncertainty.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Gradient_Boosting-9ACD32?style=for-the-badge)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Tracking_&_Registry-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-16_passing-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

---

## ⚡ Key Results (untouched test period: Jul – Dec 2024)

| Result | Value |
|---|---:|
| **1-day** company cost forecast error (WAPE) | **3.0 %** vs. 6.9 % seasonal naive (−56 %) |
| **7-day** company cost forecast error (WAPE) | **3.1 %** vs. 4.7 % seasonal naive (−35 %) |
| 90 % prediction interval, per-workload conformal | **90.8 %** actual coverage (1 and 7 days) |
| Cost incidents detected in 2024 (walk-forward) | **12 of 12** vs. 4 of 12 for the usual FinOps rule |
| Incident cost avoidable with next-day action | **63 %** vs. 16 % for the usual rule |
| **30-day** budget | ML lost to the 28-day run-rate on test → run-rate stays champion, ML runs as challenger |

Every number comes from the executed notebooks and [`reports/final_metrics.json`](reports/final_metrics.json).

📊 Executive presentation: [slides (PDF)](reports/executive_summary_deck.pdf) · [PowerPoint (.pptx)](reports/executive_summary_deck.pptx)

📄 Business report: [Executive Summary](reports/executive_summary.md) · [Model Card](reports/model_card.md)

---

## 🧭 Six decisions that shaped this project

| # | Decision | Evidence |
|---|---|---|
| 1 | **Simulate the data with ground truth** instead of using a toy export | Only known incidents and known uncertainty make anomaly recall and interval coverage *measurable* |
| 2 | **Forecast only from what is known at the origin** | Using the target day's usage halves the error in a backtest (7.3 % → 3.6 %), and is impossible in production |
| 3 | **Rolling-origin backtest with a purge gap = horizon** | A 30-day target made on 15 May ends in June; without the gap the June fold sees June |
| 4 | **Design the target and loss, then tune** | L1 on a scale-free target removed the spike-driven bias; tuning added only 0.1–0.2 pp |
| 5 | **Keep the 28-day run-rate as 30-day champion** | ML won the backtest (5.5 % vs 8.1 %) but lost the test (2.7 % vs 2.0 %) |
| 6 | **Combine specialised anomaly detectors** | Each detector catches different incidents; together 12/12, at ~7 false alert-days per month |

---

## 📌 Project Overview

Cloud infrastructure costs can change rapidly as workloads, compute usage, storage, and network traffic change.

This project builds an end-to-end machine learning pipeline to:

- **Forecast** future cloud infrastructure costs for the next 1, 7 and 30 days, per workload and in total.
- **Identify unusual spending patterns** within a day instead of at the end of the month.
- **Estimate prediction uncertainty** with calibrated 90 % intervals.
- **Expose the model through an API** (FastAPI).
- **Track experiments with MLflow** (tracking + model registry).
- **Provide a simple monitoring dashboard** (Streamlit).

The project is designed to demonstrate production-oriented machine learning rather than a standalone regression notebook.

---

## 🎯 Business Problem

A cloud engineering team wants to answer:

> **"How much are we likely to spend over the next 7 days?"**

and finance wants to know the next month, while FinOps wants to know **today** when something is burning money.

The system receives historical infrastructure metrics such as:

- CPU utilization
- Memory utilization
- Storage usage
- Network traffic
- Number of running instances
- Instance type
- Workload type
- Deployment activity
- Historical cloud cost (with its compute / storage / network / other components)
- Calendar features
- **Contracted price changes** (savings plans, storage tiering, migrations), known before they start

The model predicts:

```text
Expected cost
Prediction interval
Cost anomaly
```

---

## 🧠 Machine Learning Problem

The primary task is a supervised regression problem.

### Target

```text
daily_cloud_cost
```

For forecasting (one direct model per horizon, made at the end of day *t*):

```text
next_1_day_cost   = cost(t+1)
next_7_day_cost   = cost(t+1) + … + cost(t+7)
next_30_day_cost  = cost(t+1) + … + cost(t+30)
```

### Features

Only information known at the end of day *t* (26 features + workload identity). `tests/test_features.py` enforces
it: changing any value after the origin must not change a single feature.

```text
# cost history                      # usage history (up to t)
lag_1, lag_7, lag_14                cpu_utilization, memory_utilization, cpu_mean_7
rolling_mean_7, rolling_std_7       instance_change_7, network_change_7
rolling_mean_28, rolling_min/max_7  storage_growth_7, deployment_count_7
→ all divided by rolling_mean_7     share of compute / storage / network cost
  (scale-free), trend_28_vs_7, cv_7

# calendar of the target window     # known-in-advance prices
day_of_week, target_day_of_week     planned_price_factor
share of weekend / month-end /        (contracted price in the window vs. today,
Black Friday / holiday-freeze /        weighted by the workload's cost mix)
quarter-end days in t+1 … t+h
```

The original design listed `hour` and same-day usage. Data is daily, so `hour` was dropped; same-day usage was
**tested and rejected** as leakage (see Modeling Strategy).

---

## 🏗️ Architecture

```text
                ┌─────────────────────┐
                │ Cloud Usage Dataset │   8 workloads · 2022–2024 · daily
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Data Validation     │   duplicate export, missing metrics, component sums
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Feature Engineering │   origin-only features, known future prices
                └──────────┬──────────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
       Baseline Models          LightGBM / XGBoost / RF
       (naive, run-rate)        (one model per horizon)
              │                         │
              └────────────┬────────────┘
                           ▼
              Rolling-origin Backtest → Test once
                           │
              ┌────────────┼──────────────────┐
              ▼            ▼                  ▼
     Conformal intervals  MLflow Tracking   Anomaly detectors
                           │                (walk-forward)
                           ▼
                     Model Registry
                           │
                 ┌─────────┴─────────┐
                 ▼                   ▼
              FastAPI             Streamlit
                 │                   │
                 └─────────┬─────────┘
                           ▼
                   Cloud Cost Insights
```

---

## 📊 Dataset

The repository uses a **synthetic cloud infrastructure dataset** so that the project can be reproduced without
exposing private billing information. More importantly, a simulation provides **ground truth**: every incident is
labelled with its exact excess cost, so anomaly detection and interval coverage can be *measured*, which real billing
data never allows. Full specification: [`data/README.md`](data/README.md).

| Property | Value |
|---|---:|
| Workloads | 8 (web-api, streaming, data-warehouse, batch-etl, ml-training, dev-test, ci-cd, storage-archive) |
| Period | 2022-01-01 → 2024-12-31, daily (8,768 workload-days after cleaning) |
| Total spend | $6.35M over 3 years (~$5–6k per day) |
| Known price changes | Savings plan −25 % (2023-07) · storage tiering (2024-01) · GPU migration (2024-03) |
| Unannounced change | dev-test auto-shutdown (2023-03) |
| Seasonality | weekly, month-end batch peaks, quarter end, Black Friday, holiday freeze |
| Injected incidents | 36 (idle resources, runaway jobs, egress spikes, pricing misconfiguration, logging explosions), $97k = 1.5 % of spend |
| Data quality issues | 24 duplicate rows (one export ingested twice), 104 missing usage values |

The simulation uses rounded us-east-1 list prices. The project can later be adapted to AWS Cost and Usage Report data.

<p align="center"><img src="reports/figures/01_cost_overview.png" width="90%"></p>

Spend grows through 2022–23 and then flattens, although usage keeps growing: three contracted price changes offset
the growth. A model that only extrapolates the trend would overspend the 2024 budget.

<p align="center"><img src="reports/figures/02_workload_costs.png" width="90%"></p>

---

## 🔬 Modeling Strategy

### Validation (decided before any model)

The validation strategy is time-aware.

Random train/test splitting is intentionally avoided because future observations should not influence past observations.

- **Test set:** Jul – Dec 2024, used **once**.
- **Backtest:** monthly rolling origins from Jul 2023 to Jun 2024, expanding window.
- **Purge gap = horizon:** a training row is only used once its whole target window is observed.

<p align="center"><img src="reports/figures/06_backtest_design.png" width="85%"></p>

### The leakage trap

Same-day usage explains cost almost perfectly, but tomorrow's usage is not known today:

| 1-day model (same algorithm, same backtest) | Workload WAPE |
|---|---:|
| Honest: usage known at the origin | 7.3 % |
| Leaky: + usage of the target day | **3.6 %** (impossible in production) |

### Baseline

- Previous-day cost
- Seasonal naive (same weekday last week / last 7 days / 28-day run-rate)
- 7-day moving average
- Linear (Ridge) Regression

### Machine Learning

- Random Forest
- XGBoost
- LightGBM ✅

### Evaluation

- **WAPE** (Σ|error| / Σ actual): main metric, weights every dollar equally
- **MASE** (error relative to the seasonal naive)
- **Bias** (systematic over- or under-forecasting, what budget owners care about)
- MAE · RMSE · MAPE · R²

Every metric is reported at **workload level** (team budgets) and **company level** (errors partly cancel).

### Backtest: target design and loss mattered more than the algorithm

<p align="center"><img src="reports/figures/07_model_comparison.png" width="95%"></p>

| Company-level WAPE, backtest | 1 day | 7 days | 30 days |
|---|---:|---:|---:|
| Seasonal naive | 9.03 % | 6.13 % | 8.08 % |
| LightGBM · ratio target · L2 | 4.76 % | 5.30 % | 6.49 % |
| **LightGBM · ratio target · L1** ✅ 1 & 7 days | **4.32 %** | **4.90 %** | 5.95 % |
| **LightGBM · dollar target · L2** ✅ 30 days | 4.48 % | 5.16 % | **5.57 %** |
| Best of Random Forest / XGBoost | 4.36 % | 4.88 % | 5.44 % |

- **Scale-free target** (cost / recent 7-day mean): one global model for workloads from $200 to $1,500 per day.
- **L1 loss** forecasts the median: robust to incident spikes in the history; removes the upward bias of L2
  (+1.1 % → −0.8 % at 1 day).
- At **30 days** the ratio target kept extrapolating the 2022 growth into 2023–24, when price cuts flattened spend;
  the dollar target won.
- **Tuning** (random search, 13 candidates per horizon) added 0.08–0.20 pp. Design choices mattered several times more.

### Final evaluation on the test set

| Company-level WAPE (workload-level in brackets) | 1 day | 7 days | 30 days |
|---|---:|---:|---:|
| Naive (yesterday) | 8.0 % (10.8) | 9.1 % (13.4) | 8.4 % (13.6) |
| Seasonal naive | 6.9 % (11.6) | 4.7 % (8.2) | **2.0 % (5.1)** |
| 28-day run-rate | 9.1 % (13.9) | 3.6 % (7.5) | **2.0 % (5.1)** |
| **LightGBM (final)** | **3.0 % (5.9)** | **3.1 % (5.7)** | 2.7 % (8.6) |

<p align="center"><img src="reports/figures/09_test_forecasts.png" width="90%"></p>

**1 and 7 days: the model wins clearly** at company and workload level, with bias below 0.4 %.

**30 days: the model lost on the test set.** Per workload it was biased exactly where cost *levels* changed in 2024
(ml-training +18 % after the GPU migration, storage-archive +10 % after tiering, web-api −9 % growing beyond any
level seen in training) and for the workloads that shut down over the holiday freeze (ci-cd −16 %, dev-test −12 %).
Trees predict levels they have seen. The test half-year was also calm, the regime where a run-rate is hardest to beat.

**Decision: champion / challenger.** The 28-day run-rate stays the 30-day budget figure; the ML forecast is published
next to it and promoted only after it wins two consecutive quarters. On the six month-start budgets of the test period
the challenger was already closer (mean error 1.1 % vs 1.8 %), but six data points are not evidence.

<p align="center"><img src="reports/figures/10_error_by_workload.png" width="90%"></p>

---

## 📏 Prediction Intervals

A 90 % interval is only useful if it really contains the actual value 90 % of the time, **for every team**.

| Method (test set) | Coverage 1 d | Coverage 7 d | Coverage 30 d | Width 7 d |
|---|---:|---:|---:|---:|
| Global conformal | 91.9 % | 94.0 % | 93.0 % | ±15 % |
| **Per-workload conformal** ✅ | **90.8 %** | **90.8 %** | 85.8 % | ±15 % |
| Quantile regression (LightGBM, pinball loss) | 82.9 % | 80.0 % | 66.8 % | ±11 % |
| Company-level conformal | 92.4 % | 99.4 % | 100.0 % | ±10 % |

<p align="center"><img src="reports/figures/12_interval_coverage.png" width="90%"></p>

- **Per-workload (Mondrian) conformal** is closest to the target and has the best interval score of the conformal
  methods. A global interval looks safer on average but over-covers stable workloads (streaming, data-warehouse 100 %)
  and under-covers volatile ml-training (81 %).
- **Quantile regression** is sharper but over-confident on new data. Calibrating on out-of-sample residuals is what
  makes coverage honest.
- **Known gaps:** storage-archive (84 %) and ci-cd (79 %) under-cover at 7 days, and 30-day intervals miss the
  holiday-freeze level shifts. Company-level intervals over-cover because they were calibrated on a turbulent year.

---

## 🚨 Anomaly Detection

All detectors are scored **walk-forward** (models refit monthly on past data only). Labels are never used for fitting:
they only pick one threshold per detector on 2023-H2 and evaluate on 2024 (12 incidents, $21.6k excess cost).

| Detector (2024) | Incidents found | False alert-days / month | Precision | Incident cost avoidable* |
|---|---:|---:|---:|---:|
| Rule: cost > k × 28-day mean (common FinOps rule) | 4 / 12 | 0.4 | 67 % | 16 % |
| Rolling robust z-score | 6 / 12 | 3.1 | 26 % | 35 % |
| Forecast residual ("more than expected") | 8 / 12 | 1.9 | 40 % | 50 % |
| Effective-rate residual ("paying more for the same usage") | 2 / 12 | 0.1 | 90 % | 15 % |
| Component z-score (compute / storage / network) | 7 / 12 | 2.3 | 43 % | 7 % |
| **Combined** (forecast ∨ rate ∨ component) ✅ | **12 / 12** | 7.2 | 33 % | **63 %** |

\* Excess cost after the first alert, assuming the incident is fixed the next day. Without detection, incidents run
until the monthly bill review.

<p align="center"><img src="reports/figures/14_anomaly_detectors.png" width="90%"></p>

Each detector is specialised. The **forecast residual** catches sudden jumps but only on the first days (then the spike
is in the lags). The **effective-rate residual** (billed cost vs. usage × contracted price) is the only one that sees
**pricing misconfiguration** for its whole duration. The **component z-score** catches **small** incidents (logging
explosions worth $70–220) that are invisible in total cost.

The price is alert volume: 7.2 false alert-days per month across 8 workloads (≈ 2 per week for the FinOps team), above
the 4 / month budget used for tuning. Six tuning incidents do not pin thresholds down precisely.

<p align="center"><img src="reports/figures/15_anomaly_example.png" width="90%"></p>

---

## 📈 Example Output

Actual output of `src.predict.forecast` as of 2024-12-31 ([notebook 07](notebooks/07_forecasting.ipynb)):

```text
Cloud Cost Forecast (as of 2024-12-31)
────────────────────────────

Current daily cost        $5,890.62

Forecast

Tomorrow                  $5,632.22
Next 7 days              $38,564.63
Next 30 days            $170,655.81   (28-day run-rate, champion)

90% Prediction Interval (next 7 days)

$34,980 — $43,182
```

Actual output of `src.predict.check_anomalies` for 2024-10-10 ([notebook 09](notebooks/09_anomaly_detection.ipynb)):

```text
⚠️ Cost Anomaly Detected

Workload:          data-warehouse
Expected cost:     $825
Observed cost:     $1,109

Deviation:         +34.5%

Potential drivers:
- Billed above contracted rate for the same usage (check pricing / commitments)
- Compute cost +53% vs. 28-day median
- Network cost +32% vs. 28-day median
```

---

## 🔍 Explainability

<p align="center"><img src="reports/figures/16_shap_importance.png" width="55%"></p>

The 7-day model leans on momentum (yesterday vs. the 7-day mean, 7- vs 28-day trend), the cost mix (storage-heavy
workloads are stable), recent scale-out (instance change) and the calendar of the coming week (month end, holiday
freeze). SHAP describes the model, not causes.

---

## 🧪 Experiment Tracking

MLflow (local SQLite backend) is used to track:

- model parameters
- validation metrics
- model artifacts
- experiment runs
- model versions

`python -m src.models.train` logs one run per model and horizon in the backtest comparison, then the final forecaster
with its test metrics, and registers it as **`cloud-cost-forecaster`**.

Example:

```text
Experiment: cloud-cost-forecasting
Registered model: cloud-cost-forecaster (version 1)

Model: LightGBM (per horizon: 1 d ratio/L1 · 7 d ratio/L1 · 30 d dollars/L2)

Test, company level        1 day    7 days
WAPE                       3.04 %   3.07 %
MASE (vs seasonal naive)   0.44     0.65
Bias                      −0.37 %  −0.18 %
Workload-level R²          0.96     0.97
```

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## 🚀 Quick Start

### 1. Clone

```bash
git clone https://github.com/annisautama/Portofolio.git
cd Portofolio/projects/supervised-learning/regression/cloud-cost-forecasting
```

### 2. Create environment

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate dataset

```bash
python -m src.data.generate_data
```

### 5. Build features

```bash
python -m src.features.build_features
```

### 6. Train model

```bash
python -m src.models.train
```

Backtest comparison, tuning, final fit, test metrics, MLflow logging and the anomaly detector (≈ 10 minutes on 4 CPUs).

### 7. Run API

```bash
uvicorn api.main:app --reload
```

Open: http://127.0.0.1:8000/docs

| Endpoint | Purpose |
|---|---|
| `GET /health` | model and training cut-off |
| `GET /forecast/latest?horizon=7&workload=TOTAL` | forecast from the bundled data |
| `POST /forecast?horizon=7` | forecast from a usage history you send (≥ 35 days per workload) |
| `POST /anomaly/check` | is the last day an anomaly, and why |

### 8. Run dashboard

```bash
streamlit run app/streamlit_app.py
```

### Tests and Docker

```bash
pytest
```

```bash
docker compose up --build
```

API on http://localhost:8000, dashboard on http://localhost:8501.

> `models/*.joblib` were saved with scikit-learn 1.9.1 and LightGBM 4.7.0, which the requirements pin. With other
> versions, re-train with `python -m src.models.train`.

---

## 📓 Notebook Workflow

The notebooks are intentionally ordered as a complete ML workflow.

```text
01_generate_data                 synthetic estate, ground-truth incidents
        ↓
02_eda                           data validation, trends, seasonality, cost mix
        ↓
03_feature_engineering           origin-only features, known future prices, leakage test
        ↓
04_baseline_model                backtest design, naive / run-rate / Ridge
        ↓
05_xgboost_model                 RF / XGBoost / LightGBM × target × loss, tuning, final fit
        ↓
06_model_evaluation              test set once, error by workload, champion / challenger
        ↓
07_forecasting                   month-ahead budgets, forecast output
        ↓
08_prediction_interval           conformal vs quantile regression, coverage per workload
        ↓
09_anomaly_detection             5 detectors walk-forward, thresholds, dollars avoidable
        ↓
10_explainability_business_impact  SHAP, MLflow runs, final metrics
```

---

## 📁 Project Structure

```text
cloud-cost-forecasting/
├── README.md
├── requirements.txt · requirements-app.txt · setup.py
├── Dockerfile · docker-compose.yml
├── data/
│   ├── README.md                 # simulation specification
│   └── raw/                      # cloud_usage.csv, anomaly_events.csv (synthetic, reproducible)
├── notebooks/                    # 01 → 10, executed
├── src/
│   ├── config.py                 # workloads, prices, splits, horizons
│   ├── data/                     # generate_data.py, validate.py
│   ├── features/                 # build_features.py
│   ├── models/                   # train.py, evaluate.py, intervals.py, anomaly.py
│   ├── predict.py                # forecast + anomaly check from a raw history
│   └── tracking.py               # MLflow tracking + registry
├── api/main.py                   # FastAPI
├── app/streamlit_app.py          # dashboard
├── models/                       # forecaster.joblib, anomaly_detector.joblib
├── reports/
│   ├── executive_summary.md · executive_summary_deck.pptx · executive_summary_deck.pdf
│   ├── model_card.md · final_metrics.json · test_metrics.csv · model_comparison.csv · ...
│   └── figures/                  # 17 figures
└── tests/                        # 16 pytest tests (data, causality, metrics, intervals, API)
```

---

## 🧠 Key ML Concepts Demonstrated

- Regression and direct multi-horizon forecasting
- Time-series validation (rolling origin, purge gap)
- Leakage detection (same-day usage)
- Feature engineering: lag features, rolling statistics, scale-free features
- Known-future covariates (contracted prices, calendar)
- Gradient boosting (LightGBM, XGBoost) and Random Forest
- Target and loss design (ratio target, L1 vs L2)
- Model comparison against strong baselines
- Error analysis by workload, bias analysis
- Champion / challenger model governance
- Prediction intervals (split and Mondrian conformal, quantile regression)
- Anomaly detection (walk-forward, effective-rate monitoring, detector ensembles)
- Explainability (SHAP)
- Experiment tracking and model registry (MLflow)
- REST API (FastAPI) and dashboard (Streamlit)
- Docker and CI testing (GitHub Actions)

---

## ⚠️ Limitations

- **Synthetic data.** The simulation is realistic in structure, not in every detail. Real billing data will be noisier,
  with credits, refunds, tax and late adjustments.
- **The 30-day ML model lost to the run-rate on test**; it is a challenger, not the budget figure.
- **Anomaly thresholds were tuned on 6 incidents** and produced more false alerts in 2024 than planned (7.2 vs 4 per month).
- Incident value is modest here (1.5 % of spend); real incidents are often larger and rarer.
- Interval coverage is uneven for workloads whose volatility changed (storage, ci-cd).

---

## 🔮 Future Improvements

Potential production improvements:

- AWS Cost and Usage Report integration
- AWS Cost Explorer integration
- Real-time cost ingestion
- Feature store
- Automated model retraining
- Data drift monitoring
- Model drift monitoring
- Cloud deployment
- Cost optimization recommendations
- LLM-generated cost explanations
- **Hybrid 30-day model**: ML adjustment on top of the run-rate, to remove the level bias
- **Rolling-window conformal** recalibration for workloads whose volatility changes
- **Alert deduplication** (one alert per incident instead of per day) to cut FinOps alert fatigue

---

## 👨‍💻 Author

### Annisa Utama Berliana

Data Scientist / Machine Learning Engineer

Interested in:

`Machine Learning` · `Applied Statistics` · `Forecasting` · `MLOps` · `Production ML Systems`

---

## 📄 License

MIT License
