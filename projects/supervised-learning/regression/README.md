# 📈 Regression

### A practitioner's overview: how to predict a number that a business can actually rely on.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Statistical_Modelling-4B8BBE?style=for-the-badge)
![Gradient Boosting](https://img.shields.io/badge/LightGBM_%7C_XGBoost-Gradient_Boosting-9ACD32?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-FF6B35?style=for-the-badge)

---

Regression is the part of supervised learning that predicts a **quantity**: a price, a demand, a duration, a cost,
a lifetime value. It looks simpler than classification because there is no threshold and no class imbalance. In
practice it hides more traps, because a single number looks precise even when it is biased, leaky or wildly
uncertain.

This folder is organised as:

1. **An overview of regression concepts** (this page): the questions a data scientist asks, the choices that matter,
   and the red flags that separate a demo from a model people can plan with.
2. **Case studies** that apply those concepts end-to-end on a real problem.

---

## 📂 Case Studies

| Project | Regression type | Concepts in focus |
|---|---|---|
| ☁️ [Cloud Cost Forecasting](cloud-cost-forecasting/) | Time-series, multi-horizon | Leakage through time, rolling-origin validation, loss and target design, conformal intervals, residual-based anomaly detection, champion / challenger |
| 🚗 [Telematics Motor Insurance Pricing](telematics-motor-pricing/) | Count (claim frequency) and skewed positive (claim size) | Poisson and gamma GLMs with an exposure offset, grouped validation against synthetic near-copies, deviance and Gini, calibration per segment, GLM champion vs LightGBM challenger, pricing inside a regulatory band |

Each case study has its own README, notebooks, model card, executive summary and slide deck.

---

# 🗺️ Table of Contents

1. What Kind of Regression Problem Is This?
2. Understand the Target
3. The Loss Function Decides Which Number You Get
4. Metrics: Measure the Error the Business Feels
5. Validation: Mimic How the Model Will Be Used
6. Model Families and Their Trade-offs
7. Features, Regularisation and Assumptions
8. Residual Diagnostics
9. Uncertainty: A Number Without a Range Is a Guess
10. Prediction vs Explanation vs Causation
11. From Prediction to Decision
12. In Production
13. Regression Playbook

---

# 1️⃣ What Kind of Regression Problem Is This?

"Predict a number" covers very different problems. The type decides the validation, the loss and often the model.

| Type | Example | What makes it special |
|---|---|---|
| **Cross-sectional** | House price, salary, delivery time | Rows are (mostly) independent; random or group splits are valid |
| **Time series / forecasting** | Demand, revenue, cloud cost | Order matters; the future must never leak into the past |
| **Panel / grouped** | Sales per store per week | Many related series; a split must respect the group *and* time |
| **Count** | Calls per hour, claims per policy | Non-negative integers; variance grows with the mean (Poisson); unequal observation time needs an **exposure offset** |
| **Skewed positive** | Claim size, customer lifetime value | Long right tail; a few rows dominate the mean (Gamma, log-normal) |
| **Zero-inflated** | Spend per customer, rainfall | Many exact zeros plus a continuous tail (Tweedie, hurdle models) |
| **Bounded / proportion** | Conversion rate, utilisation | Must stay inside [0, 1] (logit link, beta regression) |
| **Censored / time-to-event** | Time to churn, time to failure | Some outcomes not yet observed (survival analysis, not plain regression) |

> **First question:** what is one independent example, and what is known at the moment the prediction is made?

---

# 2️⃣ Understand the Target

Most regression mistakes are visible in a histogram of the target before any model is trained.

### Shape

| Target looks like | Consequence | Typical response |
|---|---|---|
| Symmetric, roughly normal | Squared-error models behave well | Plain linear / tree models |
| Right-skewed (prices, income, spend) | Large values dominate L2 loss and RMSE | Log transform, or a Gamma / Tweedie loss |
| Many zeros | A single model predicts "a little" everywhere | Tweedie loss or two-part (hurdle) model |
| Very different scales across groups ($10 vs $10,000 customers) | One model learns mainly the big groups | Scale-free target (ratio to a group baseline), group-weighted metrics |
| Trend or level shifts over time | Training range ≠ future range | Detrend, model growth explicitly, or use a model that can extrapolate |

### The log-transform trap

Training on `log(y)` and taking `exp(prediction)` returns the **median**, not the mean. Totals built from those
predictions are systematically **too low**. Correct with a smearing factor (Duan), or train directly with a loss
whose natural scale is the original one (Gamma, Tweedie, Poisson with a log link).

### Where did the number come from?

- Is the target **measured** (invoice amount) or **estimated** (an analyst's valuation)?
- Is it **final** or will it be revised (late adjustments, refunds)?
- Does it include things the model should not learn (one-off write-offs, data-entry errors)?

> **Principle:** decide what the "right" prediction is for a given row (the mean? the median? a high quantile?)
> before training anything. The rest of the pipeline follows from that.

---

# 3️⃣ The Loss Function Decides Which Number You Get

For the same features, different losses estimate **different statistics** of the target's distribution. This is the
most underrated decision in regression.

| Loss | Estimates | Use when | Watch out |
|---|---|---|---|
| **Squared error (L2)** | Conditional **mean** | Predictions are summed (budgets, totals) | Sensitive to outliers and spikes |
| **Absolute error (L1)** | Conditional **median** | Outliers you do not want to chase | Totals of medians ≠ total of means on skewed data |
| **Huber** | Between mean and median | Mostly clean data with occasional outliers | One extra parameter (δ) to set |
| **Quantile / pinball** | A chosen **quantile** τ | Asymmetric costs, upper bounds, safety stock | Quantiles from training residuals are often over-confident |
| **Poisson** | Mean of a count | Counts, rates per exposure | Assumes variance ≈ mean |
| **Gamma** | Mean of a positive skewed target | Claim severity, durations | Target must be strictly positive |
| **Tweedie** | Mean of zero-inflated positive targets | Spend, insurance pure premium | Power parameter to choose |

$$
\underbrace{\arg\min_c \; \mathbb{E}[(Y-c)^2]}_{\text{L2}} = \text{mean}
\qquad
\underbrace{\arg\min_c \; \mathbb{E}|Y-c|}_{\text{L1}} = \text{median}
\qquad
\underbrace{\arg\min_c \; \mathbb{E}\,\rho_\tau(Y-c)}_{\text{pinball}} = \tau\text{-quantile}
$$

**Example:** a demand series with occasional promotion spikes. L2 learns part of every spike and drifts upward on
normal days; L1 ignores the spikes and stays centred on normal demand. Which is "right" depends on whether the next
period contains a promotion and how the forecast is used.

**Example:** claim counts per policy. Policies are observed for different lengths of time, so a Poisson model with a
log(exposure) offset predicts claims **per policy-year**: a 3-month policy without a claim is not evidence of a
claim-free year. Squared error on raw counts would ignore both the exposure and the variance growing with the mean.

> **Principle:** choose the statistic the decision needs, then the loss that estimates it, then the algorithm.

---

# 4️⃣ Metrics: Measure the Error the Business Feels

Regression metrics disagree with each other, and the disagreement tells you something about the data.

| Metric | Formula (idea) | Strength | Weakness |
|---|---|---|---|
| **MAE** | mean \|y − ŷ\| | Same unit as the target, easy to explain | Not comparable across scales |
| **RMSE** | √ mean (y − ŷ)² | Penalises large misses | Dominated by a few outliers |
| **MAPE** | mean \|y − ŷ\| / y | Unit-free, intuitive | **Explodes near zero**; rewards under-forecasting |
| **sMAPE** | symmetric % error | Bounded | Still unstable near zero, hard to interpret |
| **WAPE** | Σ\|y − ŷ\| / Σ y | Unit-free, weights every unit (dollar, item) equally | Hides errors on small segments |
| **MASE** | MAE / MAE of a naive forecast | Directly answers "do we beat the simple method?" | Needs a sensible naive benchmark |
| **Bias** | Σ(ŷ − y) / Σ y | Direction of the error: planners care about this most | Can be zero while errors are large |
| **R²** | 1 − SSE / SST | Familiar, unit-free | **Depends on the variance of the test set**, not only on the model |
| **RMSLE** | RMSE on log(1 + y) | Relative errors on skewed targets | Penalises under-prediction more |
| **Pinball loss / coverage** | Quantile and interval quality | Evaluates uncertainty, not only point forecasts | Needs several quantiles to be meaningful |
| **Poisson / gamma deviance** | Likelihood-based error for counts and skewed amounts | Matches the GLM loss; handles exposure | Not in the target's unit |
| **Gini / Lorenz curve** | How well predictions rank rows from low to high | The standard measure of risk segmentation in pricing | Says nothing about the level: check calibration too |

### Why R² misleads

R² compares the model with "predict the mean of the test set". On data with large differences **between groups**
(small vs large stores) almost any model scores R² > 0.9, because predicting the group level is easy. On a calm test
period with little variance, a good model can score R² < 0. Neither says how many units the forecast misses.

### Aggregation level matters

Errors on individual items partly cancel when summed. Always report the metric at the level each user acts on:
per item (operations), per team (budget owners) and in total (finance).

> **Principle:** select on one metric that weights errors the way the business does, report bias separately, and
> always compare to a naive baseline.

---

# 5️⃣ Validation: Mimic How the Model Will Be Used

The validation design decides whether the reported error will hold tomorrow. It matters more than the algorithm.

| Data structure | Correct split | Wrong split and its symptom |
|---|---|---|
| Independent rows | Random K-fold, hold-out test | (usually fine) |
| Repeated entities (customers, stores, patients) | **Group K-fold**: an entity is either in train or in test | Random split: the model memorises entities, error looks far too small |
| Time-ordered | **Rolling / expanding origin** (time-series CV) | Random split: the model sees the future |
| Target spans a window (sum of next 30 days) | Rolling origin **+ purge gap = horizon** | Training targets overlap the validation period |
| Panel (many series over time) | Time split, optionally grouped | Either leak above |

<p align="center">
<img src="cloud-cost-forecasting/reports/figures/06_backtest_design.png" width="80%">
<br><sub>Example: rolling-origin backtest with a purge gap, from the Cloud Cost Forecasting case study.</sub>
</p>

### Leakage in regression

| Leak | Example |
|---|---|
| Feature measured after the target | Using today's usage to predict today's bill |
| Target encoded into a feature | "Average price in this neighbourhood" computed including the row itself |
| Preprocessing fit on all data | Scaler, imputer or target encoder fitted before the split |
| Duplicates across splits | Re-ingested rows, the same property listed twice |
| Synthetic near-copies | Oversampled (SMOTE) data: a nearest-neighbour model scores AUC 0.84 on a random split, 0.63 once neighbourhoods are kept together |
| Same-period measurements | Kilometres driven **during** the policy year: fine for pay-per-km, not for a premium fixed upfront (Gini 0.55 vs 0.29) |

> **Principle:** the split must recreate the moment of prediction. If a result looks too good, look for the leak
> before celebrating.

---

# 6️⃣ Model Families and Their Trade-offs

| Family | Strengths | Weaknesses | Typical use |
|---|---|---|---|
| **Naive baselines** (last value, seasonal naive, mean, run-rate) | Free, robust, hard to beat on stable data | No features | Always: the bar every model must clear |
| **Linear / regularised** (OLS, Ridge, Lasso, Elastic Net) | Interpretable, extrapolates, fast, stable | Needs manual non-linearity and interactions | Inference, small data, strong baselines |
| **GLM** (Poisson, Gamma, Tweedie, logit link) | Right distribution for counts, skew and bounds | Still linear on the link scale | Insurance pricing, counts, rates |
| **GAM / splines** | Smooth non-linear effects, still interpretable | Interactions must be specified | Risk curves, dose–response |
| **Tree ensembles** (Random Forest, XGBoost, LightGBM, CatBoost) | Non-linearity and interactions for free, strong on tabular data | **Cannot extrapolate** beyond training targets; step-wise output | Most tabular prediction tasks |
| **Neural networks** | Images, text, very large data, many related series | Data-hungry, harder to explain and validate | Unstructured inputs, large-scale forecasting |
| **Classical time series** (ETS, ARIMA, Prophet) | Built-in trend and seasonality, intervals | One series at a time, limited covariates | Few, long, clean series |

### Trees do not extrapolate

A tree predicts an average of training targets, so it can never predict a value above the largest one it has seen.
On trending data, after price changes or for a fast-growing segment, a tree-based model will be **biased toward the
past level**. The usual defences: predict a ratio or a change instead of a level, add known-future covariates, or
combine with a model that carries the level forward.

### Baseline → simple → complex

The order matters. A naive forecast tells you how hard the problem is; a linear model tells you how much structure is
simple; a boosted model tells you how much is non-linear. Tuning comes last and usually adds the least.

> **Principle:** the best model is the simplest one that beats the baseline **on the test set**, not only in the
> backtest.

---

# 7️⃣ Features, Regularisation and Assumptions

### Feature engineering for regression

| Idea | Example |
|---|---|
| Ratios and rates | Price per m², cost per active user |
| Domain formulas | `usage × unit price`, `area × location index` |
| Lags and rolling statistics (time series) | Value 1, 7, 28 periods ago; rolling mean and spread |
| Calendar | Day of week, month end, holidays, paydays |
| Known-future covariates | Planned prices, promotions, scheduled events |
| Interactions | Weekend × workload type, size × location |
| Encodings | One-hot for few categories; out-of-fold target encoding for many |

Features help when they encode the **mechanism** that generates the target. Measure every feature group with an
ablation on the validation design, not by intuition.

### Regularisation

| Method | Penalty | Effect |
|---|---|---|
| Ridge | L2 on coefficients | Shrinks correlated features together; stable |
| Lasso | L1 on coefficients | Sets some coefficients to exactly zero (selection) |
| Elastic Net | Mix | Selection with stability under correlation |
| Tree ensembles | Depth, leaves, learning rate, subsampling, min samples per leaf | Limits variance of individual trees |

### Classical linear-regression assumptions: when do they matter?

| Assumption | Violated when | Matters for **prediction**? | Matters for **inference** (p-values, CIs)? |
|---|---|---|---|
| Linearity | Curved relationships | Yes: biased predictions | Yes |
| Independent errors | Time series, grouped data | Yes, through validation | **Yes**: standard errors far too small |
| Constant variance (homoscedasticity) | Error grows with the level | Intervals wrong width | Yes (use robust SE) |
| Normal errors | Skewed or heavy-tailed residuals | Little, for point forecasts | For small samples |
| No perfect multicollinearity | Duplicated or derived features | Little | **Yes**: unstable coefficients (check VIF) |

> **Principle:** for prediction, validation is the test of the assumptions. For inference, the assumptions *are* the
> result, so they must be checked explicitly.

---

# 8️⃣ Residual Diagnostics

The residuals (actual − predicted) show what the model has not learned.

| Plot | Healthy | Problem it reveals |
|---|---|---|
| Residual vs prediction | Flat band around zero | Funnel shape → heteroscedasticity; curve → missing non-linearity |
| Residual vs each feature | No pattern | Missing transformation or interaction |
| Residual over time | No drift, no autocorrelation | Trend not captured; structural break; data drift |
| Residual by segment | Centred at zero for every group | Bias against a segment (fairness, planning risk) |
| Actual vs predicted | Points around the diagonal | Compression toward the mean (over-regularised, can't extrapolate) |
| Q–Q plot of residuals | Close to the line | Heavy tails → intervals from normal theory will be too narrow |

Large residuals are also useful in their own right: in operations they are the basis of **anomaly detection**
("cost is far above what the model expected").

<p align="center">
<img src="cloud-cost-forecasting/reports/figures/10_error_by_workload.png" width="80%">
<br><sub>Example: error and bias by segment reveal where a model must not be trusted (Cloud Cost Forecasting).</sub>
</p>

---

# 9️⃣ Uncertainty: A Number Without a Range Is a Guess

### Two different intervals

| | Confidence interval | Prediction interval |
|---|---|---|
| Describes uncertainty about | The **average** outcome for these features | **One new** outcome |
| Width | Shrinks with more data | Never narrower than the noise in the data |
| Use | Inference ("the effect of size on price") | Planning ("next month's cost will be between …") |

Business users almost always need **prediction intervals**.

### Methods

| Method | Idea | Strength | Weakness |
|---|---|---|---|
| Parametric (OLS / GLM) | Assume an error distribution | Closed form | Wrong if assumptions fail |
| Quantile regression | Fit the 5 % and 95 % quantiles directly | Flexible, heteroscedastic | Often **over-confident** out of sample |
| Bootstrap | Refit on resampled data | General | Expensive; ignores model misspecification |
| **Conformal prediction** | Calibrate interval width on out-of-sample residuals | **Coverage guarantee** under exchangeability | Needs a held-out calibration set; time series need care |
| Bayesian | Posterior predictive distribution | Full distribution, priors | Computation, prior choices |

### Check coverage per segment

A 90 % interval should contain the truth 90 % of the time **for each segment**, not only on average. A global interval
often over-covers stable segments and under-covers volatile ones. Group-wise (Mondrian) calibration fixes that.

> **Principle:** report interval **coverage** and **width** on the test set, overall and per segment.

---

# 🔟 Prediction vs Explanation vs Causation

The same regression can answer three different questions. Confusing them is a common and costly mistake.

| Question | Example | What is needed |
|---|---|---|
| **Prediction**: what will happen? | "What will this house sell for?" | Good validation; features may be correlated proxies |
| **Explanation**: what does the model rely on? | "Why did the model price this house high?" | SHAP, partial dependence, coefficients |
| **Causation**: what happens if we act? | "How much will a renovation add to the price?" | Experiments, or causal methods (controls, instruments, diff-in-diff) |

- SHAP and feature importance describe the **model**, on **that data**, not the world. A feature that does not vary
  in the test period gets zero importance there, even if it matters.
- A coefficient in a regression with confounders is **not** the effect of changing that feature.
- Correlated features share importance arbitrarily; interpret groups, not single features.

---

# 1️⃣1️⃣ From Prediction to Decision

A regression output becomes valuable only when a decision rule uses it.

| Decision situation | What to predict | Why |
|---|---|---|
| Symmetric costs, totals matter (budgets) | Mean (L2) | Sums of means are unbiased |
| Over- and under-prediction cost differently (inventory, staffing) | A **quantile** τ = C_under / (C_under + C_over) | The newsvendor solution: e.g. stock-outs cost 3× overstock → plan at the 75th percentile |
| Risk limits, SLAs | Upper quantile or interval | "With 95 % confidence the job finishes within …" |
| Ranking only (which leads first) | Any well-ordered score | Calibration of the level matters less |
| Detecting the unusual | Residuals vs an interval | Alert when the actual falls outside what was expected |

### Champion / challenger

When a simple baseline is already in use, a new model should run **next to it** and be promoted only after it wins
on fresh data for long enough. Backtest wins do not guarantee test wins, especially in calm periods where simple
methods are hardest to beat.

---

# 1️⃣2️⃣ In Production

| Concern | What to monitor | Action |
|---|---|---|
| **Accuracy** | Error and bias per segment and horizon | Alert when above the agreed threshold |
| **Data drift** | Feature distributions vs training | Investigate before the error rises |
| **Concept drift** | Residual trend over time | Re-fit; check for structural breaks (prices, policies) |
| **Interval coverage** | Share of actuals inside the interval | Recalibrate |
| **Extrapolation** | Inputs outside the training range | Flag predictions as low-confidence |
| **Data contract** | Schema, missing values, duplicates, late data | Block the run, don't predict on bad data |

Packaging that makes a regression model trustworthy: a reusable `src/` package, executed notebooks, unit tests for
feature causality (no future leak), experiment tracking (MLflow), an API, a model card stating intended use and
limits, and an executive summary for non-technical owners.

---

# 🧠 Regression Playbook

| # | Question | Red flag |
|---|---|---|
| 1 | What is one independent example, and what is known at prediction time? | A feature measured after the target |
| 2 | Which regression type is this (time series, count, skewed, zero-inflated, bounded)? | Squared error on counts or heavy-tailed targets without thought |
| 3 | Which statistic does the decision need: mean, median or a quantile? | Using the default loss without asking |
| 4 | Was a log transform reversed correctly? | `exp(pred)` summed into totals |
| 5 | Does the split recreate the moment of prediction? | Random K-fold on time series or repeated entities |
| 6 | What does the naive baseline score? | No baseline in the report |
| 7 | Does the metric weight errors like the business? | MAPE on near-zero targets; selecting on R² |
| 8 | Is the model biased overall and per segment? | Only error size reported, never direction |
| 9 | Can the future leave the training range? | Tree models on trending or level-shifting data |
| 10 | Are the intervals calibrated on unseen data, per segment? | Quantile intervals trusted without checking coverage |
| 11 | Is this prediction, explanation or causation? | Feature importance presented as "impact of changing X" |
| 12 | Did the model beat the current method on fresh data? | Shipping on backtest results alone |
| 13 | Where must the model not be trusted? | No limitations section |

---

# ☁️ Case Study: Cloud Cost Forecasting

The [Cloud Cost Forecasting](cloud-cost-forecasting/) project applies this overview to a time-series regression:
forecasting daily cloud spend per team for the next 1, 7 and 30 days, with prediction intervals and anomaly alerts.

| Concept from this page | How it shows up in the case study |
|---|---|
| Regression type (§1) | Panel time series: 8 workloads × 3 years, direct multi-horizon targets |
| Leakage (§5) | Using the target day's usage halves the error, and is impossible in production: rejected |
| Validation (§5) | Rolling-origin backtest with purge gap = horizon; test half-year used once |
| Loss and target (§2, §3) | Scale-free ratio target + L1 for 1 and 7 days; dollar target + L2 for 30 days |
| Metrics (§4) | WAPE for selection, MASE vs seasonal naive, bias per workload |
| Trees don't extrapolate (§6) | 30-day bias where cost levels shifted after price changes |
| Uncertainty (§9) | Per-workload conformal intervals reach target coverage; quantile regression was over-confident |
| Decision (§11) | Run-rate stays champion for 30-day budgets; ML is the challenger |
| Residuals (§8) | Forecast and effective-rate residuals combined into an anomaly detector |

➡️ Full write-up, notebooks and slides: [cloud-cost-forecasting/](cloud-cost-forecasting/)

---

# 🚗 Case Study: Telematics Motor Insurance Pricing

The [Telematics Motor Insurance Pricing](telematics-motor-pricing/) project applies this overview to count and severity
regression: predicting claims per policy-year from driving data, turning them into a tariff an actuary can file, and
working out what it is worth to an Indonesian insurer under OJK tariff bands.

<p align="center">
<img src="telematics-motor-pricing/reports/figures/00_overview.png" width="90%">
</p>

| Concept from this page | How it shows up in the case study |
|---|---|
| Regression type (§1) | Claim **counts** with exposure (4,494 claims on 86,024 policy-years) and skewed claim **amounts** |
| Loss (§3) | Poisson GLM with a log(exposure) offset for frequency; gamma GLM for severity |
| Metrics (§4) | Poisson deviance for selection; Gini for risk ranking: **0.27 → 0.55** with driving data |
| Validation and leakage (§5) | SMOTE-generated data: 5-fold CV grouped by 1,000 clusters. A random split inflates LightGBM's lead over the GLM from +0.031 to +0.125 |
| Same-period leakage (§5) | Measured kilometres are known only at the end of the year: Gini 0.55 for pay-per-km, 0.29 for an upfront premium |
| Model families (§6) | GLM champion, readable factor by factor; LightGBM challenger adds only +0.02 Gini |
| Residuals by segment (§8) | Observed / expected 0.87-1.22 in every decile; one-way checks show braking and mileage need banding |
| Prediction vs causation (§10) | Harsh-braking effect ×1.35 per doubling, ×1.21-1.28 if crashes themselves recorded brakes |
| Decision (§11) | The OJK band moves the price at most ±4.7 %, so the value is in retention, coaching and underwriting |
| External check | Same code on 678,013 real French policies (freMTPL2): calibrated 0.92-1.04 per decile |

➡️ Full write-up, notebooks and slides: [telematics-motor-pricing/](telematics-motor-pricing/)

---

# 🧰 Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data | pandas, NumPy |
| Statistical models | statsmodels (Poisson / gamma GLMs), scikit-learn (linear, GLM) |
| Machine learning | scikit-learn, LightGBM, XGBoost, CatBoost |
| Uncertainty | Conformal prediction, quantile regression, bootstrap |
| Explainability | SHAP, partial dependence |
| Visualisation | Matplotlib, Seaborn |
| MLOps | MLflow, FastAPI, Streamlit, Docker, pytest, GitHub Actions |

---

# 👨‍💻 Author

## Annisa Utama Berliana

Interested in:

`Machine Learning` · `Predictive Analytics` · `Time Series Forecasting` · `Insurance Pricing` · `Explainable AI` · `MLOps` · `Data-driven Decision Making` · `Agentic AI` · `AI Engineering` · `Deep Learning`

---

## ⭐ If You Find This Interesting

Read the concepts above, then open a case study to see them applied with real numbers, executed notebooks and an
executive summary.

> **Built with Python, Machine Learning, and a focus on numbers that hold up in production.**
