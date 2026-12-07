# 📈 Regression

### How a data scientist turns "predict a number" into a forecast the business can plan with.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM_%7C_XGBoost-Gradient_Boosting-9ACD32?style=for-the-badge)
![Conformal](https://img.shields.io/badge/Conformal_Prediction-Uncertainty-6A5ACD?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-FF6B35?style=for-the-badge)
![MLflow](https://img.shields.io/badge/MLflow-Tracking_&_Registry-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)

---

A regression model outputs a number, and a number looks precise. That is the trap. Before that number can drive a
budget, an alert or a staffing plan, a data scientist has to answer:

- What exactly is being predicted, **as of when**, and over which horizon?
- Which loss function decides **which number** the model returns: the mean, the median or a quantile?
- Which error metric tells the truth when targets range from $200 to $1,500 a day?
- Does the model have to **extrapolate** beyond anything it has seen?
- How wide is the uncertainty, and is that width honest **for every team**?
- When does a simple baseline remain the better choice?

The project in this folder answers these questions on a forecasting problem, the most common and most error-prone
form of regression in business.

---

## 📂 Projects

| | ☁️ [Cloud Cost Forecasting](cloud-cost-forecasting/) |
|---|---|
| **Question** | How much will each team spend in the next 1, 7 and 30 days, and is today's spend normal? |
| **Task** | Direct multi-horizon regression on time series + residual-based anomaly detection |
| **Data** | Simulated cloud estate with ground truth: 8 workloads, 3 years daily, 3 price changes, 36 labelled incidents |
| **Unit of independence** | One **forecast origin** (day *t*); neighbouring days share most of their history |
| **Validation** | Rolling-origin backtest (12 monthly folds), purge gap = horizon, test half-year used once |
| **Selection metric** | Company-level WAPE |
| **Final model** | LightGBM per horizon: scale-free target + L1 (1, 7 days), dollar target + L2 (30 days) |
| **Uncertainty** | 90 % intervals, per-workload split conformal |
| **Decision layer** | Champion / challenger for budgets; 3 combined detectors for daily alerts |
| **Headline** | Next-day error 3.0 % vs 6.9 % baseline; 90.8 % interval coverage; 12 / 12 incidents found |
| **Verdict** | Ready for a shadow pilot at 1 and 7 days; **run-rate stays the 30-day budget** |
| **Deck** | [PDF](cloud-cost-forecasting/reports/executive_summary_deck.pdf) |

---

# 🔬 The Regression Workflow

Each step is a decision, and each decision is written down with evidence.

```text
 1. FRAME       What is predicted, as of when, over which horizon, at which level of aggregation?
      │
      ▼
 2. AUDIT       Leakage through time, duplicates, gaps, structural breaks (price changes)
      │
      ▼
 3. VALIDATE    Rolling origins with a purge gap, BEFORE choosing a model
      │
      ▼
 4. MEASURE     Scale-aware metrics, bias, and a naive baseline to beat
      │
      ▼
 5. DESIGN      Target transformation and loss function: which statistic do we want?
      │
      ▼
 6. MODEL       Baselines → linear → trees → boosting; tune last
      │
      ▼
 7. QUANTIFY    Prediction intervals, checked for coverage per segment
      │
      ▼
 8. DECIDE      Champion / challenger, use residuals for anomalies
      │
      ▼
 9. SHIP        Package, test, monitor, and state where the model must NOT be trusted
```

---

# 1️⃣ Frame the Problem: Predict What, As Of When?

"Forecast cloud cost" is not yet a regression problem. Three choices turn it into one.

| Choice | Options | Decision | Why |
|---|---|---|---|
| **Origin** | What is known when the forecast is made? | End of day *t*: history up to *t* + contracted prices | That is when the forecast runs in production |
| **Horizon** | Recursive (predict tomorrow, feed it back) vs **direct** (one model per horizon) | Direct, h ∈ {1, 7, 30} | No error compounding; each horizon gets its own features and loss |
| **Target** | Cost on day *t+h* vs **sum** over *t+1 … t+h* | Sum over the window | Budgets are about totals, not a single day 30 days out |
| **Level** | Per workload vs company total | Model per workload, report both | Teams own workload budgets; Finance owns the total |

> **Principle:** write the target as a formula with an explicit origin. If you cannot say what is known at the
> moment of prediction, you cannot detect leakage.

---

# 2️⃣ Audit the Data Before Modelling

### 🚨 Leakage through time

Same-day usage explains cost almost perfectly, which makes it the most tempting feature and the most dangerous one.

| 1-day model, same algorithm and backtest | Workload WAPE |
|---|---:|
| Honest: usage known at the origin | 7.3 % |
| Leaky: + usage of the target day | **3.6 %** (impossible in production) |

<p align="center"><img src="cloud-cost-forecasting/reports/figures/05_leakage.png" width="70%"></p>

A unit test guards this: changing any value **after** the origin must leave every feature unchanged.

### 🚨 Structural breaks

The bill is `usage × price`. Three contracted price changes (savings plan −25 %, storage tiering, GPU migration)
flattened spend while usage kept growing. A model that only sees past cost learns the wrong trend. Because prices
are **known in advance**, the contracted price factor enters as a **known-future covariate**: one of the few features
allowed to describe the target window.

<p align="center"><img src="cloud-cost-forecasting/reports/figures/01_cost_overview.png" width="85%"></p>

### 🧹 Data quality

24 re-ingested duplicate rows (which would double-count cost) and 104 missing usage values are removed or
interpolated, and the rules are encoded in a data-validation step that runs before training and in the API.

> **Principle:** for every feature ask "is this known at the origin?", and for every trend ask "is this a change in
> demand or a change in price?".

---

# 3️⃣ Choose the Validation Before the Model

Random K-fold on time series lets the model learn from the future. The design here mimics production exactly.

| Element | Setting | Why |
|---|---|---|
| Test set | Jul – Dec 2024, used **once** | An honest final number |
| Backtest | 12 monthly rolling origins, Jul 2023 – Jun 2024, expanding window | Model selection on many periods, not one lucky split |
| **Purge gap = horizon** | A training row is used only once its whole target window is observed | A 30-day target made on 15 May ends in June: without the gap, the June fold sees June |

<p align="center"><img src="cloud-cost-forecasting/reports/figures/06_backtest_design.png" width="85%"></p>

> **Principle:** in forecasting the leak is usually in the **target window**, not in the features. Purge it.

---

# 4️⃣ Choose the Metric That Matches the Decision

Regression metrics disagree with each other, and the disagreement is informative.

| Metric | What it answers | Watch out |
|---|---|---|
| **WAPE** = Σ\|error\| / Σ actual | "How many dollars are we off, per dollar spent?" | ✅ main metric: big workloads weigh more, like in the budget |
| **MAPE** | Average % error per row | Explodes on small values: the run-rate has **30 %** MAPE but **13.9 %** WAPE because weekend dev-test days are near $0 |
| **MASE** | Error relative to the seasonal naive | < 1 means the model beats "same as last week" |
| **Bias** | Systematic over- or under-forecasting | Budget owners care about this more than about error size |
| **RMSE** | Penalises large misses | Dominated by incident spikes |
| **R²** | Share of variance explained | **Misleading here**, see below |

### Why R² is not used for selection

| 30-day test | Workload R² | Company R² | Company WAPE |
|---|---:|---:|---:|
| 28-day run-rate | **0.98** | 0.12 | 2.0 % |
| LightGBM | 0.95 | −0.53 | 2.7 % |

Workload-level R² is high for **any** model, because most of the variance is *between* workloads ($200 vs $1,500 a day),
which even a naive forecast gets right. Company R² swings around because a calm test half-year has little variance to
explain. Neither tells Finance how many dollars the forecast misses.

> **Principle:** choose a scale-aware metric that weights errors the way the business does, report bias separately,
> and always compare against a naive forecast (MASE).

---

# 5️⃣ Design the Target and the Loss: Which Number Do You Want?

The loss function decides **which statistic** the model estimates. This is the most underrated decision in regression.

| Loss | Model estimates | Use when |
|---|---|---|
| L2 (squared error) | Conditional **mean** | Totals must add up; few outliers |
| L1 (absolute error) | Conditional **median** | History contains spikes you do not want to forecast forward |
| Pinball / quantile | A **quantile** | You need an upper bound (but check calibration, see step 7) |

### Target transformation

Workloads range from $200 to $1,500 a day. Predicting dollars forces trees to learn each workload's level separately.
Predicting the **ratio** `cost(t+1…t+h) / (h × 7-day mean)` makes the target scale-free, so one global model learns
patterns shared across workloads.

| Company WAPE, backtest | 1 day | 7 days | 30 days |
|---|---:|---:|---:|
| Seasonal naive | 9.03 % | 6.13 % | 8.08 % |
| LightGBM · ratio · L2 | 4.76 % | 5.30 % | 6.49 % |
| **LightGBM · ratio · L1** ✅ 1 & 7 days | **4.32 %** | **4.90 %** | 5.95 % |
| **LightGBM · dollars · L2** ✅ 30 days | 4.48 % | 5.16 % | **5.57 %** |
| Best of Random Forest / XGBoost | 4.36 % | 4.88 % | 5.44 % |

- **L1 removed the spike-driven bias**: incidents in the history pulled the L2 model upward (+1.1 % bias at 1 day → −0.8 %).
- **The ratio target lost at 30 days**: it extrapolated the 2022 growth rate into 2023–24, when price cuts had
  flattened spend. Each horizon got its own target and loss.
- **The algorithm mattered least**: Random Forest, XGBoost and LightGBM were within a few tenths of a point.

<p align="center"><img src="cloud-cost-forecasting/reports/figures/07_model_comparison.png" width="95%"></p>

> **Principle:** decide which statistic you need, then choose the loss and the target scale to match. Only then
> compare algorithms.

---

# 6️⃣ Model: Baseline First, Tune Last

| Step | Models | Lesson |
|---|---|---|
| Naive baselines | Yesterday, same weekday last week, 7-day mean, 28-day run-rate | The bar to beat, and at 30 days the winner |
| Linear | Ridge | Strong first step (1-day company WAPE 9.0 % → 5.9 %), but trees cut it further to 4.3 % |
| Trees | Random Forest, XGBoost, **LightGBM** | Similar accuracy; LightGBM fastest |
| Tuning | Random search, 13 candidates per horizon | **+0.08 – 0.20 pp**, several times smaller than the target and loss design |

### 🌲 Trees do not extrapolate

A tree predicts an average of training targets, so it can never forecast a level above what it has seen. On the test
set the 30-day model was biased exactly where cost **levels** moved in 2024:

| Workload | 30-day bias | Cause |
|---|---:|---|
| ml-training | +18 % | GPU migration lowered the price level |
| storage-archive | +10 % | Storage tiering |
| web-api | −9 % | Grew beyond any level seen in training |
| ci-cd / dev-test | −16 % / −12 % | Holiday freeze shutdowns |

<p align="center"><img src="cloud-cost-forecasting/reports/figures/10_error_by_workload.png" width="90%"></p>

Scale-free targets (1 and 7 days) and known-future price factors are the two defences used here.

> **Principle:** if the future can leave the range of the training data, a tree-based model needs a target that stays
> in range, or a simpler model that carries the level forward.

---

# 7️⃣ Quantify Uncertainty, and Check It Per Segment

A point forecast without a range invites false precision. A range is only useful if a 90 % range contains the truth
90 % of the time, **for each team**, not only on average.

| Method (test set) | Coverage 1 d | Coverage 7 d | Coverage 30 d | Width 7 d |
|---|---:|---:|---:|---:|
| Global conformal | 91.9 % | 94.0 % | 93.0 % | ±15 % |
| **Per-workload conformal** ✅ | **90.8 %** | **90.8 %** | 85.8 % | ±15 % |
| Quantile regression (pinball loss) | 82.9 % | 80.0 % | 66.8 % | ±11 % |

- **Quantile regression looks sharper but is over-confident** on new data: it learns quantiles of the *training*
  residuals, which are smaller than out-of-sample errors.
- **Split conformal** calibrates on out-of-sample (backtest) errors, so coverage holds.
- **Global** conformal hits 90 % on average by over-covering stable workloads (100 %) and under-covering volatile
  ml-training (81 %). **Per-workload** (Mondrian) conformal fixes that.

<p align="center"><img src="cloud-cost-forecasting/reports/figures/12_interval_coverage.png" width="90%"></p>

> **Principle:** calibrate intervals on out-of-sample errors and check coverage per segment. Average coverage hides
> the teams that get misleading ranges.

---

# 8️⃣ Turn Forecasts into Decisions

### 🏆 Champion / challenger: when the baseline wins

At 30 days the ML model won the backtest (5.5 % vs 8.1 % WAPE) but **lost the test** (2.7 % vs 2.0 %) to the 28-day
run-rate. The test half-year was calm, exactly the regime where a run-rate is hardest to beat.

| Option | Decision |
|---|---|
| Ship ML because it won the backtest | ❌ The last six months say otherwise |
| Drop ML | ❌ One calm half-year is not enough evidence either |
| **Run-rate stays the budget figure; ML published next to it, promoted after two winning quarters** | ✅ |

<p align="center"><img src="cloud-cost-forecasting/reports/figures/11_monthly_budget.png" width="80%"></p>

### 🚨 Residuals are an anomaly detector

A good regression model defines "expected". Large residuals are "unexpected". Three regression residuals were
combined, each specialised:

| Detector (2024, walk-forward) | Incidents found | False alert-days / month | Incident cost avoidable |
|---|---:|---:|---:|
| Rule: cost > k × 28-day mean | 4 / 12 | 0.4 | 16 % |
| Forecast residual: "more than expected" | 8 / 12 | 1.9 | 50 % |
| Effective-rate residual: "paying more for the same usage" | 2 / 12 | 0.1 | 15 % |
| Component residual (compute / storage / network) | 7 / 12 | 2.3 | 7 % |
| **Combined** ✅ | **12 / 12** | 7.2 | **63 %** |

The **effective-rate** detector is a regression of cost on `usage × contracted price` (Huber loss, robust to the
incidents themselves): the only detector that sees a pricing misconfiguration for its whole duration. The cost of
catching everything is alert volume, about 2 false alerts a week, which is stated rather than hidden.

<p align="center"><img src="cloud-cost-forecasting/reports/figures/15_anomaly_example.png" width="90%"></p>

> **Principle:** the business decision, not the leaderboard, decides which forecast is used. Keep simple baselines in
> production as champions until the model has earned the switch.

---

# 9️⃣ Explain and Ship Responsibly

### 🔍 Explainability

SHAP on the 7-day model shows momentum (`lag_1_rel`, `trend_28_vs_7`), cost mix, recent scale-out and the
target-window calendar (month end, holiday freeze) as the main drivers. Weekend share and the price factor are
constant in the test half-year and therefore carry no signal there: an explanation describes the model **on that
data**, not the world.

<p align="center"><img src="cloud-cost-forecasting/reports/figures/16_shap_importance.png" width="60%"></p>

### 🚢 Packaging

| Component | Cloud Cost Forecasting |
|---|---|
| Reusable code | `src/` package: config, data validation, features, models, intervals, anomaly, prediction |
| Notebooks | 10 notebooks executed end-to-end; every number in the README comes from them |
| Tests | 16 `pytest` tests: data contracts, feature causality (no future leak), metrics, API |
| Tracking | MLflow runs for every backtest, registered model `cloud-cost-forecaster` |
| Serving | FastAPI (`/forecast`, `/anomaly/check`), Streamlit dashboard |
| Engineering | Docker, docker-compose, GitHub Actions CI |
| Communication | Executive summary, model card, 9-slide deck |

### ⚠️ Stating the limits is part of the deliverable

| Must not be used for | Before scaling |
|---|---|
| Automatic shutdown of resources, automatic savings-plan purchases | 90-day shadow pilot on real billing exports (credits, refunds, late adjustments) |
| 30-day budgets (until ML wins two quarters) | Re-tune anomaly thresholds on real incidents; recalibrate intervals monthly |

---

# 🧠 Regression Playbook

The checklist this folder is built against.

| # | Question | Red flag |
|---|---|---|
| 1 | What is known at the moment of prediction? | A feature measured during the target window |
| 2 | Is the target a single point or a window total? | Forecasting "day 30" when the budget needs "days 1–30" |
| 3 | Does the validation mimic production time order? | Random K-fold on time series |
| 4 | Is the target window purged from training? | Training rows whose target overlaps the validation period |
| 5 | What does the naive forecast score? | No MASE or naive comparison in the report |
| 6 | Does the metric weight errors like the business? | Selecting on MAPE with near-zero targets, or on R² |
| 7 | Is the forecast biased? | Reporting only error size, never direction |
| 8 | Which statistic does the loss estimate? | Using L2 on spiky data and wondering about upward bias |
| 9 | Can the future leave the training range? | Tree models on trending or level-shifting data |
| 10 | Do the intervals cover per segment? | Only average coverage reported; quantiles trusted without checking |
| 11 | Did the model beat the baseline on the **test**, not only the backtest? | Shipping on backtest results alone |
| 12 | Where must the model not be trusted? | No limitations section |

---

# 📊 Summary of Lessons

| Lesson | Evidence |
|---|---|
| Leakage through time looks like a great model | Target-day usage halves the error (7.3 % → 3.6 %) and cannot exist in production |
| Target and loss design beat algorithm choice and tuning | L1 + scale-free target: 9.0 % → 4.3 %; tuning +0.1–0.2 pp; algorithms within tenths |
| Metrics disagree for a reason | MAPE 30 % vs WAPE 13.9 % on the same forecast; workload R² 0.98 for a run-rate |
| Trees do not extrapolate | 30-day bias of +18 % / −16 % where cost levels shifted |
| Baselines can win | 28-day run-rate beat ML at 30 days on test (2.0 % vs 2.7 %) → champion / challenger |
| Uncertainty must be calibrated and segmented | Quantile regression 67–83 % coverage; per-workload conformal 90.8 % |
| Residuals are a product too | Combined residual detectors: 12 / 12 incidents, 63 % of incident cost avoidable |
| Honest limits build trust | Losses and alert volume reported next to the wins |

---

# 🧰 Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data | pandas, NumPy |
| Modelling | scikit-learn, LightGBM, XGBoost |
| Uncertainty | Split conformal prediction, quantile regression |
| Explainability | SHAP |
| Visualisation | Matplotlib, Seaborn |
| Tracking | MLflow (tracking + model registry) |
| Serving | FastAPI, Streamlit |
| Engineering | pytest, Docker, GitHub Actions |
| Communication | Executive summary, model card, slide deck |

---

# 👨‍💻 Author

## Annisa Utama Berliana

Interested in:

`Machine Learning` · `Predictive Analytics` · `Time Series Forecasting` · `Explainable AI` · `MLOps` · `Data-driven Decision Making` · `Agentic AI` · `AI Engineering` · `Deep Learning`

---

## ⭐ If You Find This Interesting

Start with the [executive summary deck](cloud-cost-forecasting/reports/executive_summary_deck.pdf), then follow the
[notebooks](cloud-cost-forecasting/notebooks/) in order to see each decision being made with evidence.

> **Built with Python, Machine Learning, and a focus on forecasts that hold up in production.**
