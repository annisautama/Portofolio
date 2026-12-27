# 🎯 Supervised Learning

### Learning from labelled history to make better decisions about the future.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Gradient Boosting](https://img.shields.io/badge/XGBoost_%7C_LightGBM_%7C_CatBoost-Gradient_Boosting-189FDD?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-FF6B35?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployment-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)

---

Supervised learning is the part of machine learning that most companies actually run in production. The idea is
simple: show a model many past examples where the answer is known (**labelled data**) so it can predict the answer
for new cases where it is not known yet.

The practice is not simple. Most supervised models that fail in production do not fail because of the algorithm.
They fail because the label meant something else, a feature leaked the answer, the validation did not resemble
reality, or nobody decided what to *do* with the prediction.

This page is an overview of how I approach supervised learning end to end:

1. **Concepts**: what supervised learning is, and the decisions that matter more than the choice of algorithm
2. **Real-world use cases**: where it creates value for a company, and how that value is measured
3. **Case studies**: three end-to-end projects in this repository, with one walked through in detail

---

# 🗺️ Table of Contents

1. What Is Supervised Learning?
2. Classification vs Regression
3. The Supervised Learning Workflow
4. Ten Concepts That Separate a Demo from a Production Model
5. Real-World Use Cases and Business Value
6. How the Value Is Measured
7. Case Studies in This Repository
8. Featured Case Study: Predictive Maintenance
9. Supervised Learning Playbook
10. Tech Stack

---

# 1️⃣ What Is Supervised Learning?

A supervised model learns a function `f(X) → y` from examples:

```text
   HISTORY (labelled)                                   NEW CASE (unlabelled)

   features X               label y                     features X
   ───────────────────────  ─────────                   ───────────────────────
   temp, torque, wear ...   failed?     ──► learn f ──► temp, torque, wear ...   ──► f(X) = P(fail) = 0.82
   amount, merchant ...     fraud?                      amount, merchant ...     ──► f(X) = P(fraud) = 0.03
   usage, region ...        cost ($)                    usage, region ...        ──► f(X) = $12,400 ± 900
```

Three ingredients define every supervised problem:

| Ingredient | Question to ask | Typical trap |
|---|---|---|
| **Unit (one row)** | What exactly is one example: a customer, a transaction, a machine cycle, a day? | Rows that are not independent (many rows per customer) inflate scores |
| **Label `y`** | Who produced it, when, and what does it really mean? | A label recorded *after* the decision ("account closed") instead of the event of interest ("customer churned") |
| **Features `X`** | Would this value be known at the moment the prediction is made? | Leakage: a feature that is a consequence of the label |

If any of the three is wrong, no algorithm will fix it.

---

# 2️⃣ Classification vs Regression

| | Classification | Regression |
|---|---|---|
| **Predicts** | A category: fail / not fail, fraud / legit, low / medium / high risk | A number: price, demand, cost, duration |
| **Output that matters** | A calibrated **probability**, then a **threshold** or ranking | A point estimate **and an interval** |
| **Typical metrics** | PR-AUC, ROC-AUC, recall at fixed precision, log-loss, Brier score | MAE, WAPE, RMSE, pinball loss, interval coverage |
| **Typical pitfall** | Accuracy on imbalanced data (96 % accurate and catches nothing) | R² that looks great on a trending series; a precise-looking number with no range |
| **Overview in this repo** | [🧭 Classification](classification/) | [📈 Regression](regression/) |

Variants that appear in practice: **multi-class** (which product?), **ordinal** (low < medium < high risk),
**multi-label** (several tags at once), **time-series forecasting** (regression where time order is the main
constraint), **survival analysis** (*when* will it happen?), and **ranking** (which items first?).

---

# 3️⃣ The Supervised Learning Workflow

Every project in this folder follows the same path. Each step is a decision written down with evidence, not a
default.

```text
 1. FRAME       Business decision → prediction target → unit of analysis → cost of each error
      │
      ▼
 2. AUDIT       Label provenance, leakage, duplicates, missingness, class balance, data drift
      │
      ▼
 3. VALIDATE    Choose the split that mimics production BEFORE choosing a model
      │
      ▼
 4. MEASURE     Choose the metric that matches the decision, plus a naive baseline
      │
      ▼
 5. MODEL       Baseline → simple → complex; feature engineering; ablation; tune last
      │
      ▼
 6. TRUST       Calibration, uncertainty, error analysis by segment, explainability
      │
      ▼
 7. DECIDE      Turn predictions into actions: thresholds, cost curves, tiers, champion / challenger
      │
      ▼
 8. SHIP        Package, test, monitor drift, document what the model must NOT be used for
```

---

# 4️⃣ Ten Concepts That Separate a Demo from a Production Model

### 1. Frame the decision before the model

A model is useful only if someone acts on it. "Predict churn" becomes useful as "rank the 2,000 customers the
retention team can call this week". That reframing changes the metric (precision in the top 2,000), the label
window, and the features allowed.

### 2. Data leakage is the most expensive bug

Leakage is any information in the training data that would not be available at prediction time. Leakage does
not show up as an error message. It shows up as a model that looks excellent in development and fails in
production.

| Leakage type | Example |
|---|---|
| **Target leakage** | A "failure mode" column that is filled in *after* the machine fails |
| **Temporal leakage** | Using the target day's usage to forecast that day's cost |
| **Group leakage** | Seconds from the same trip in both train and test |
| **Preprocessing leakage** | Scaling or imputing with statistics computed on the full dataset |

Rule of thumb: **if a result is too good to be true, look for leakage first.**

### 3. Validation must mimic how the model is used

| Situation | Split |
|---|---|
| Independent rows | Stratified hold-out + k-fold cross-validation |
| Many rows per entity (customer, patient, trip) | Group k-fold / leave-one-group-out |
| Time matters | Rolling-origin (walk-forward) backtest, with a gap equal to the horizon |
| Distribution changes over time | Train on the past, test on later periods; report per period |

The test set is touched **once**, at the end. Model selection, tuning and thresholds use training data only.

### 4. Choose the metric the business feels

| Decision | Better metric than accuracy |
|---|---|
| Rare event, limited inspection capacity | PR-AUC, recall at fixed precision, precision@k |
| Probabilities feed a price or expected loss | Log-loss, Brier score, calibration curve |
| Budget forecast | WAPE / MAE at the aggregation level the budget uses |
| Planning with a safety margin | Quantile (pinball) loss, interval coverage |

### 5. Always beat a baseline

A dummy classifier, last week's value, a seasonal naive forecast or the current business rule. If the model does
not clearly beat it on the right metric, the right answer is to keep the baseline. I report that openly as a
result, not as a failure.

### 6. Features beat tuning

Domain-driven features usually add more than hyperparameter search. In the predictive maintenance case study,
physics-based features improved PR-AUC by **+0.107**; tuning added **+0.014**.

### 7. Bias, variance and model families

| Family | Strength | Watch out for |
|---|---|---|
| Linear / logistic regression | Interpretable, stable, extrapolates | Misses interactions unless engineered |
| Decision trees | Readable rules | High variance |
| Random forest / gradient boosting | Strong default on tabular data | Do not extrapolate; need care with probabilities |
| Neural networks | Images, text, sequences | Rarely the best choice for small tabular data |

Regularisation, cross-validation and learning curves are how I control the bias-variance trade-off, not intuition.

### 8. Probabilities must be calibrated

If a model says "30 % risk", about 30 % of such cases should happen. Calibration (isotonic, Platt) matters
whenever probabilities feed a cost calculation, a price or a threshold.

### 9. Predictions become value only through a decision rule

The default threshold of 0.5 is almost never right. The cost-optimal threshold comes from the cost of each error:

```text
p* = C_FP / (C_FP + C_FN − C_TP)
```

For regression, the decision is often a quantile ("plan for the 90th percentile") rather than the mean.

### 10. Explain, monitor, and say what the model must not do

SHAP and partial dependence show *what* the model learned, and whether it matches the real mechanism. Monitoring
covers input drift, prediction drift and label-delayed performance. A model card states the intended use and,
just as importantly, the uses that are out of scope.

---

# 5️⃣ Real-World Use Cases and Business Value

| Industry | Supervised problem | Type | Business value |
|---|---|---|---|
| 🏭 **Manufacturing** | Will this machine fail in the next cycle / week? | Classification | Planned repairs instead of downtime; lower spare-part and overtime cost |
| 🏦 **Banking** | Will this applicant default? Is this transaction fraud? | Classification | Fewer losses at the same approval rate; faster decisions with fewer manual reviews |
| 🛡️ **Insurance** | How risky is this driver? What will this claim cost? | Ordinal classification / regression | Risk-based pricing and coaching; claim reserves that are closer to actual payouts |
| 📱 **Telco / SaaS** | Which customers will churn next month? | Classification | Retention budget spent on customers who are actually at risk and can be saved |
| 🛒 **Retail / e-commerce** | How many units will sell per store per week? | Regression (forecasting) | Less stock-out and less overstock; better promotion planning |
| 🚚 **Logistics** | When will this delivery arrive? | Regression | Reliable ETAs, better routing and staffing |
| ☁️ **Tech / FinOps** | What will next month's cloud bill be? Is today's spend abnormal? | Regression + anomaly detection | Accurate budgets; cost incidents caught the next day instead of at month end |
| 🏥 **Healthcare** | Will this patient be readmitted within 30 days? | Classification | Follow-up care targeted where it prevents readmissions |
| 👥 **HR** | Which candidates are likely to succeed / which employees may leave? | Classification | Better retention planning. Needs strong fairness and governance checks |
| 📣 **Marketing** | Who will respond to this offer? | Classification / uplift | Higher campaign ROI by contacting fewer, better-chosen customers |

### The value always comes from one of four levers

| Lever | Example |
|---|---|
| 💰 **Reduce cost** | Fix machines before they fail; stop paying for idle cloud resources |
| 📈 **Increase revenue** | Keep customers who would have churned; price risk more accurately |
| ⚠️ **Reduce risk** | Detect fraud and credit default earlier; flag safety issues |
| ⏱️ **Save time** | Automate the clear cases so experts review only the uncertain ones |

---

# 6️⃣ How the Value Is Measured

Model metrics are necessary but not sufficient. A business stakeholder needs the impact in their own units.

| Model metric | Business translation |
|---|---|
| Recall 90 % at precision 52 % | "We catch 9 of 10 failures; about one inspection in two finds a real problem" |
| WAPE 3 % on 7-day forecasts | "The weekly budget is within ±3 % on average" |
| 90 % prediction interval with 91 % coverage | "The range we give is right 9 times out of 10, as promised" |
| Cost curve at the chosen threshold | "Expected cost falls from $X to $Y per quarter" |

Before production, value is validated in steps: **offline backtest → shadow mode (predict, do not act) →
controlled pilot / A/B test → rollout with monitoring**.

---

# 7️⃣ Case Studies in This Repository

| Project | Problem | Type | Headline result | What it shows |
|---|---|---|---|---|
| 🏭 [**Predictive Maintenance**](classification/predictive-maintenance-classification/) | Will this machine cycle end in failure? | Binary classification, 3.4 % positives | **61 of 68 failures caught** (89.7 % recall), PR-AUC 0.905; estimated cost $680k → $190k | Leakage audit, physics-based features, calibration, cost-optimal threshold |
| 🚗 [**Telematics Motor Insurance Pricing**](regression/telematics-motor-pricing/) | Does driving behaviour predict claims, and what is it worth to an Indonesian insurer under OJK tariff bands? | Count regression: Poisson claim-frequency GLM (champion) vs LightGBM (challenger) | **Gini 0.27 → 0.55** with telematics on 100k policies; riskiest decile ×60 the claim frequency of the safest | Raw sensor data to rating variables, cluster-grouped CV against SMOTE leakage, rating table, dislocation and off-balance, OJK business case |
| ☁️ [**Cloud Cost Forecasting**](regression/cloud-cost-forecasting/) | What will the cloud bill be, and is today's spend abnormal? | Multi-horizon regression | **WAPE 3.0 %** at 1 day (vs 6.9 % naive); **12 of 12** cost incidents detected; 90 % intervals with 90.8 % coverage | Temporal leakage, rolling-origin backtest, conformal intervals, champion / challenger (the simple run-rate kept for 30-day budgets) |

Each project has executed notebooks, a tested `src` package, a Streamlit app, Docker, a model card, an executive
summary and a slide deck.

---

# 8️⃣ Featured Case Study: Predictive Maintenance

> 📂 Full project: [**classification/predictive-maintenance-classification**](classification/predictive-maintenance-classification/)
> · [Executive summary](classification/predictive-maintenance-classification/reports/executive_summary.md)
> · [Slides (PDF)](classification/predictive-maintenance-classification/reports/executive_summary_deck.pdf)
> · [Model card](classification/predictive-maintenance-classification/reports/model_card.md)

### The business problem

Unplanned machine failures stop production and turn a planned repair into an emergency repair. The question for
the maintenance team: **which machines should be inspected before they fail?**

### How each supervised learning concept was applied

| Step | What was done | Why it matters |
|---|---|---|
| **Frame** | One row = one machine cycle; label = machine failure (3.4 % of 10,000 cycles, AI4I 2020 dataset) | A rare-event problem: accuracy is meaningless (a dummy model is 96.6 % accurate and catches nothing) |
| **Audit for leakage** | Five failure-mode columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) removed. Alone they give PR-AUC 0.85 | They are recorded *because* the machine failed: target leakage that would collapse in production |
| **Validate** | Stratified 80/20 hold-out; 5-fold CV for every choice; test set used once | Model, tuning and threshold were chosen without seeing the test set |
| **Measure** | PR-AUC as the selection metric | It focuses on the rare failures, not on the 96.6 % normal cycles |
| **Engineer features** | Temperature difference, mechanical power, overstrain (tool wear × torque) | Each isolates a physical failure mechanism. PR-AUC +0.107, against +0.014 from tuning |
| **Model** | Dummy → logistic regression → tree → random forest → HistGradientBoosting / XGBoost | Tuned HistGradientBoosting selected (CV PR-AUC 0.907) |
| **Trust** | Isotonic calibration; SHAP explanations; recall by failure mechanism | 100 % recall on heat, power and overstrain failures; only 40 % on tool wear and 25 % on random failures, reported openly |
| **Decide** | Cost-based threshold: missed failure $10,000, false alarm $500, planned repair $1,500 (illustrative) | Optimal threshold **0.06**, not 0.5. Theory (0.056) and data agree, which confirms the calibration |
| **Ship** | Streamlit risk dashboard, Docker, tests, model card | Recommended as a **shadow-mode pilot**, not as a safety system |

### Results on the untouched test set (2,000 cycles, 68 failures)

| Metric | Value |
|---|---:|
| Failures caught | **61 of 68 (89.7 % recall)** |
| Precision at threshold 0.06 | 51.7 % (about one inspection in two finds a real problem) |
| PR-AUC / ROC-AUC | 0.905 / 0.981 |
| Total cost vs reactive maintenance (illustrative costs) | **$680,000 → $190,000 (−72 %)** |

### Value for the company

- **Less downtime:** 9 of 10 failures become planned interventions.
- **Lower maintenance cost:** an estimated 72 % reduction against purely reactive maintenance, under stated cost
  assumptions, with a sensitivity table for other cost levels.
- **Explainable alerts:** each alert points to a mechanism (heat, power, overstrain), so technicians know what to
  check.
- **Honest scope:** synthetic data, weak on tool-wear failures, costs to be replaced with real plant figures before a
  pilot.

---

# 🧠 Supervised Learning Playbook

```text
□ Is the decision, its owner and the cost of each error written down?
□ Is one row clearly defined, and are rows independent (or grouped in validation)?
□ Could every feature be known at prediction time?
□ Does the validation split mimic production (time, groups, drift)?
□ Is there a naive baseline, and does the model beat it on the decision metric?
□ Did feature understanding come before hyperparameter tuning?
□ Are probabilities calibrated / intervals checked for coverage?
□ Is the threshold or decision rule derived from costs, not left at 0.5?
□ Are errors analysed by segment, and do explanations match domain knowledge?
□ Is there a monitoring plan and a list of uses that are out of scope?
```

---

# 🧰 Tech Stack

| Area | Tools |
|---|---|
| Data | pandas, NumPy, PyArrow |
| Modelling | scikit-learn, XGBoost, LightGBM, CatBoost |
| Validation and tuning | Stratified / group / time-series CV, RandomizedSearchCV |
| Trust | Calibration (isotonic, Platt), conformal prediction, SHAP |
| Visualisation | Matplotlib, Seaborn |
| Deployment | Streamlit, FastAPI, Docker, MLflow, pytest, GitHub Actions |

---

# 👨‍💻 Author

## Annisa Utama Berliana

Data scientist focused on turning machine learning into decisions a business can trust: clear framing, honest
validation, and measurable impact.

---

## ⭐ If You Find This Interesting

Explore the case studies above, or start with the
[Predictive Maintenance executive summary](classification/predictive-maintenance-classification/reports/executive_summary.md).
