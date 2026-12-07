# 🧭 Classification

### How a data scientist turns "predict a label" into a decision the business can trust.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Gradient Boosting](https://img.shields.io/badge/XGBoost_%7C_CatBoost-Gradient_Boosting-189FDD?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-FF6B35?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployment-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)

---

Fitting a classifier is the easy part. The hard part, and the part this folder is about, is everything around the fit:

- What is one row, and what does the label mean?
- Which evaluation tells the truth about tomorrow's data?
- Which metric matches the decision?
- Can the probabilities be trusted?
- Where should the threshold be, and who pays for each kind of mistake?
- What should the model **not** be used for?

The two projects below answer these questions on two very different problems. Comparing them is the point: the
same toolkit led to **opposite conclusions** about feature engineering, calibration and validation, because the
data was different.

---

## 📂 Projects

| | 🏭 [Predictive Maintenance](predictive-maintenance-classification/) | 🚗 [Usage-Based Insurance Driver Risk](usage-based-insurance-driver-risk/) |
|---|---|---|
| **Question** | Will this machine cycle end in failure? | How risky is this second, trip and driver? |
| **Task** | Binary, rare positive class (3.4 %) | 4-class **ordinal** (Low → Very High), rare top classes |
| **Data** | AI4I 2020: 10,000 machine cycles | POLIDriving: 33,319 seconds at 1 Hz from 4 trips |
| **Unit of independence** | One cycle (rows are independent) | One **trip** (neighbouring seconds are near-copies) |
| **Validation** | Stratified hold-out + 5-fold CV | **Leave-one-trip-out** |
| **Selection metric** | PR-AUC | Log-loss |
| **Final model** | Tuned HistGradientBoosting + isotonic calibration | Tuned class-balanced CatBoost, uncalibrated |
| **Decision layer** | Cost-optimal threshold (0.06) | Cost matrix + 0–100 trip score + 4 tiers |
| **Headline** | 61 of 68 failures caught (89.7 % recall), PR-AUC 0.905 | 4 of 4 unseen trips ranked correctly, elevated-risk AUC 0.925 |
| **Verdict** | Ready for a shadow-mode pilot | Ready for ranking and coaching, **not** for pricing |
| **Deck** | [PDF](predictive-maintenance-classification/reports/executive_summary_deck.pdf) | [PDF](usage-based-insurance-driver-risk/reports/executive_summary_deck.pdf) |

---

# 🔬 The Classification Workflow

Both projects follow the same path. Each step is a decision, and each decision is written down with evidence.

```text
 1. FRAME       What is a row? What does the label really mean? What decision uses it?
      │
      ▼
 2. AUDIT       Leakage, duplicates, label provenance, class balance
      │
      ▼
 3. VALIDATE    Choose the split that mimics production BEFORE choosing a model
      │
      ▼
 4. MEASURE     Choose the metric that matches the decision
      │
      ▼
 5. MODEL       Baseline → simple → complex; ablate features; tune last
      │
      ▼
 6. CALIBRATE   Test whether probabilities mean what they say
      │
      ▼
 7. DECIDE      Turn probabilities into actions with explicit costs
      │
      ▼
 8. EXPLAIN     Check the model learned the mechanism, and flag governance risks
      │
      ▼
 9. SHIP        Package, test, monitor, and state what the model must NOT do
```

---

# 1️⃣ Frame the Problem: What Is One Row?

The first question is not "which algorithm?" but **"what is one independent example?"**

| | Predictive Maintenance | UBI Driver Risk |
|---|---|---|
| Row | One machine cycle | One second of driving |
| Independent unit | The row itself | The **trip** (thousands of correlated rows) |
| Label type | Binary | Ordinal: being off by one level is better than being off by three |
| Business output | Failure probability → inspect or not | Trip risk score → tier → coach, review or monitor |

Getting this wrong silently breaks everything downstream. In the UBI project the label changes in only
**4.6 %** of consecutive seconds, so a random split puts near-identical seconds on both sides of the split.

> **Principle:** the unit of the evaluation split must be the unit the model will meet in production.
> New machines' cycles → split by row. New drivers → split by trip or driver.

---

# 2️⃣ Audit the Data Before Modelling

Most failures in production classification come from the data, not the algorithm. Both projects found an issue that
would have produced impressive and wrong numbers.

### 🚨 Target leakage (Predictive Maintenance)

The dataset ships five failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`). They are **consequences** of a failure,
only known after it happens. With only those flags and no sensor data, a decision tree reaches **PR-AUC 0.85**.
They were removed from the features and kept for diagnostics only.

### 🚨 Duplicate data and synthetic labels (UBI)

- One published trip (`furious_2`) is an **exact copy** of another (`yolanda_1`). Left in, it leaks across folds.
- **97 %** of Very High seconds come from one synthetic driver.
- Labels were **propagated** from 1,980 expert-checked seconds using the same 14 signals, so they are a proxy of
  risk, not insurance claims.

<p align="center">
<img src="predictive-maintenance-classification/reports/figures/02_failure_modes.png" width="45%">
<img src="usage-based-insurance-driver-risk/reports/figures/01_risk_mix_by_trip.png" width="50%">
</p>

> **Principle:** ask "could this column exist at prediction time?" and "where did this label come from?" for every
> column and every label. A result that is too good to be true usually is.

---

# 3️⃣ Choose the Validation Before the Model

The validation design decides whether the reported number will hold in production. It matters more than the choice
of algorithm.

| Project | Design | Why |
|---|---|---|
| Predictive Maintenance | Stratified 80/20 hold-out, 5-fold stratified CV on train, test touched **once** | Rows are independent; stratification keeps 3.4 % failures in every fold |
| UBI Driver Risk | **Leave-one-trip-out** | Rows inside a trip are correlated; the model must generalise to new trips |

What happens with the wrong design, using the same model on the UBI data:

| Evaluation design | Macro F1 |
|---|---:|
| Random 5-fold | **0.968** ❌ leaky |
| Last 20 % of each trip | 0.566 |
| Leave-one-trip-out | **0.426** ✅ honest |

<p align="center"><img src="usage-based-insurance-driver-risk/reports/figures/05_split_leakage.png" width="65%"></p>

The random split overstates quality by more than **2×**. Every downstream choice (model, threshold, tier) would be
tuned to a number that does not exist.

> **Principle:** group-aware (`GroupKFold`, leave-one-group-out) or time-aware splits for any data with repeated
> entities or time order. Thresholds and calibrators are fitted on training or out-of-fold data only.

---

# 4️⃣ Choose the Metric That Matches the Decision

Accuracy is almost never the right metric for business classification.

> In Predictive Maintenance, a model that **never** predicts failure is **96.6 % accurate** and catches **zero** failures.

| Metric | When it is the right choice | Used in |
|---|---|---|
| **PR-AUC** | Rare positive class; the goal is to rank positives above negatives | Predictive Maintenance (selection) |
| **Recall / Precision at a threshold** | The operating point the business will run | Predictive Maintenance (reporting) |
| **Log-loss** | The output feeds pricing or expected-cost decisions, so probability quality matters | UBI (selection) |
| **Macro F1** | Every class matters equally, including rare ones | UBI (reporting) |
| **Ordinal MAE** | Classes are ordered; off by one is better than off by three | UBI |
| **Elevated-risk ROC-AUC** | The action is binary (High+ vs. the rest) even though the label has 4 levels | UBI |
| **Brier score / calibration curve** | Probabilities are used as probabilities | Both |
| **Trip-level Spearman** | The business acts on entities, not rows | UBI |

Why UBI was selected on **log-loss** rather than macro F1: the decision tree had the **best** baseline macro F1
(0.505) and the **worst** probabilities (log-loss 1.90). Sharp, wrong probabilities are dangerous when a premium or an
expected cost is computed from them.

> **Principle:** pick the metric from the decision backwards. Report several metrics, and select on one.

---

# 5️⃣ Model: Baseline First, Ablate Features, Tune Last

Both projects compare a **Dummy** baseline, a **linear** model, a **tree**, and **ensembles / gradient boosting**
on identical folds, with and without engineered features.

### ⚙️ Feature engineering: the same idea, opposite outcomes

| | Predictive Maintenance | UBI Driver Risk |
|---|---|---|
| Engineered features | Temperature gap, mechanical power, overstrain (wear × torque) | Speed vs. road limit, harsh braking / acceleration, rolling variability, heart-rate change |
| Effect | **+0.107 PR-AUC** for the selected model (0.786 → 0.893) | **No consistent gain**; CatBoost log-loss worse (0.573 → 0.658) |
| Why | The features encode the **physical rules that generate failures** | The labels were **propagated from the raw signals**, so nothing outside them can explain the label better |

<p align="center">
<img src="predictive-maintenance-classification/reports/figures/08_model_comparison_ablation.png" width="48%">
<img src="usage-based-insurance-driver-risk/reports/figures/06_model_comparison.png" width="48%">
</p>

The lesson is not "feature engineering always helps" or "it never helps". **Features help when they encode the
mechanism that produces the label.** If the labelling process is itself a function of the raw inputs, you cannot
feature-engineer your way past it.

### 🎛️ Tuning comes last

| Project | Gain from features | Gain from tuning |
|---|---:|---:|
| Predictive Maintenance | +0.107 PR-AUC | +0.014 PR-AUC |
| UBI Driver Risk | none | log-loss 0.573 → 0.522 |

Understanding the data mattered about **8×** more than tuning in Predictive Maintenance.

### ⚖️ Class imbalance

Both projects use **class weights** (`class_weight="balanced"`, `scale_pos_weight`, CatBoost
`auto_class_weights="Balanced"`) instead of resampling, so validation folds keep the real class mix. The decision
threshold, not the resampling, decides how aggressive the model is.

---

# 6️⃣ Calibrate, Then Check It Actually Worked

A probability of 0.07 should mean that about 7 in 100 such cases are positive. Both projects tested calibration,
and got **opposite answers**.

| | Predictive Maintenance | UBI Driver Risk |
|---|---|---|
| Method | Isotonic, 5-fold, inside the training set | Isotonic and sigmoid, fitted on other trips only (nested) |
| Result | Brier 0.0054; cost-optimal threshold 0.06 matches the theoretical 0.056 | Log-loss **worse**: 0.522 → 0.814 (isotonic), 0.759 (sigmoid) |
| Decision | ✅ Ship calibrated | ❌ Ship uncalibrated, use for **ranking only** |
| Why | 8,000 independent rows to fit the calibration map | Only 2–3 trips per fit: the map learns trip-specific risk mixes |

<p align="center">
<img src="predictive-maintenance-classification/reports/figures/11_calibration.png" width="38%">
<img src="usage-based-insurance-driver-risk/reports/figures/08_calibration.png" width="58%">
</p>

> **Principle:** calibration is a hypothesis to test, not a step to apply. When it fails, narrow the model's allowed
> use (ranking instead of pricing) and make calibration on more data a go-live requirement.

---

# 7️⃣ Turn Probabilities into Decisions

A classifier does not make decisions. A **decision rule** applied to its probabilities does, and that rule should be
derived from the cost of each error.

### 🏭 Binary: cost-optimal threshold

With a missed failure costing $10,000, a false alarm $500 and a planned repair $1,500:

```text
p* = C_FP / (C_FP + C_FN − C_TP) = 0.056      empirical optimum (out-of-fold) = 0.06
```

| Strategy | Total cost (test set) |
|---|---:|
| No model (reactive) | $680,000 |
| Default threshold 0.50 | $195,500 |
| **Cost-optimal threshold 0.06** | **$190,000** |

The threshold also moves with the cost assumptions (0.35 at $2,000 per miss, 0.02 at $20,000), so Finance, not the
data scientist, owns that input.

### 🚗 Multiclass: cost matrix + expected cost

Under-estimating risk costs 3× more per level than over-estimating it. Instead of `argmax`, the model picks the class
with the **minimum expected cost**:

| Rule | Elevated risk under-estimated | Seconds flagged High+ |
|---|---:|---:|
| Most likely class (`argmax`) | 79 % | 4.3 % |
| **Minimum expected cost** | **54 %** | 12.5 % |

Seconds are then aggregated into a **0–100 trip score** and four tiers (Preferred, Standard, Watch, Intervention).

<p align="center">
<img src="predictive-maintenance-classification/reports/figures/12_cost_curve.png" width="48%">
<img src="usage-based-insurance-driver-risk/reports/figures/09_trip_scores.png" width="48%">
</p>

> **Principle:** the threshold is a business parameter. Make the cost assumptions explicit, show the sensitivity, and
> choose the threshold on training data so the test set stays honest.

---

# 8️⃣ Explain: Did the Model Learn the Mechanism?

SHAP is used for two different jobs: **validating** the model and **governing** it.

| | Predictive Maintenance | UBI Driver Risk |
|---|---|---|
| Top drivers | Rotational speed, tool wear, temperature gap, torque, power | Heart rate, visibility, precipitation, speed |
| What it confirmed | U-shaped risk on power, a jump once overstrain passes 1: **the physics of failure** | Harsh braking barely matters, consistent with how labels were built |
| What it raised | – | **Heart rate is health data**; weather is outside the driver's control → fairness review before any pricing use |

<p align="center">
<img src="predictive-maintenance-classification/reports/figures/15_shap_dependence.png" width="95%">
</p>
<p align="center">
<img src="usage-based-insurance-driver-risk/reports/figures/10_shap_importance.png" width="60%">
</p>

> **Principle:** explanations describe the model, not causality. Use them to catch artefacts and to surface ethical
> and regulatory risks early.

---

# 9️⃣ Ship Responsibly

Both projects are packaged the same way, so a model is reproducible, testable and explainable to a non-technical
owner.

| Component | Both projects |
|---|---|
| Reusable code | `src/` package: config, data loading, features, models, training, evaluation, prediction |
| Notebooks | Executed end-to-end, every number in the README comes from them |
| Tests | `pytest`: data contracts, feature causality, decision rules, prediction API |
| CI | GitHub Actions on every push |
| App | Streamlit risk card |
| Container | Docker + docker-compose |
| Communication | Executive summary, model card, 9-slide deck |

### ⚠️ Stating the limits is part of the deliverable

| Project | Must not be used for | Before scaling |
|---|---|---|
| Predictive Maintenance | Unsupervised automatic shutdowns; real plants without re-calibration | Shadow mode on plant data, tool-wear model, cost review with Finance |
| UBI Driver Risk | Premium pricing, claim decisions | 30+ drivers with claims labels, calibration on held-out drivers, behaviour-only model, fairness review |

---

# 🧠 Classification Playbook

The checklist both projects were built against.

| # | Question | Red flag |
|---|---|---|
| 1 | What is one independent example? | Random split on grouped or time-ordered data |
| 2 | Could every feature exist at prediction time? | A feature that is a consequence of the label |
| 3 | Where did the labels come from? | Labels generated from the same features you train on |
| 4 | Are there duplicates across splits? | Identical rows or entities in train and test |
| 5 | What does the dummy baseline score? | Celebrating 96 % accuracy on a 96 / 4 split |
| 6 | Which metric matches the decision? | Selecting on accuracy or F1 when probabilities drive the action |
| 7 | Do features help, measured by ablation? | Adding features without a controlled comparison |
| 8 | Are the probabilities calibrated on unseen data? | Calibrating on the test set, or assuming it worked |
| 9 | What does each error cost, and who owns that number? | A 0.5 threshold chosen by default |
| 10 | Does the explanation match domain knowledge? | Top features that a domain expert finds absurd |
| 11 | Who could be harmed, and what data is sensitive? | Health or protected data used for pricing |
| 12 | What must the model not be used for? | No limitations section |

---

# 📊 Summary of Lessons

| Lesson | Evidence |
|---|---|
| Validation design matters more than the algorithm | UBI macro F1: 0.97 random split vs. 0.43 unseen trips |
| Leakage can hide in plain sight | Failure-mode flags alone: PR-AUC 0.85; a duplicated trip in a published dataset |
| Accuracy hides failure | 96.6 % accuracy with zero failures caught |
| Domain features beat tuning, when they encode the mechanism | +0.107 vs. +0.014 PR-AUC; no gain when labels came from raw signals |
| Calibration must be earned | Worked with 8,000 rows; failed with 3 trips |
| Thresholds come from costs | $680k → $190k; under-estimated risk 79 % → 54 % |
| Explainability is also governance | Heart rate as top driver triggers privacy and fairness review |
| Honest limits build trust | Both projects state what the model must not be used for |

---

# 🧰 Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data | pandas, NumPy |
| Modelling | scikit-learn, XGBoost, LightGBM, CatBoost |
| Evaluation | scikit-learn metrics, custom cost and ordinal metrics |
| Explainability | SHAP |
| Visualisation | Matplotlib, Seaborn |
| App | Streamlit |
| Engineering | pytest, Docker, GitHub Actions |
| Communication | Executive summaries, model cards, slide decks |

---

# 👨‍💻 Author

## Annisa Utama Berliana

Interested in:

`Machine Learning` · `Predictive Analytics` · `Explainable AI` · `MLOps` · `Data-driven Decision Making` · `Agentic AI` · `AI Engineering` · `Deep Learning`

---

## ⭐ If You Find This Interesting

Start with either project's executive summary deck, then follow the notebooks in order to see each decision being
made with evidence.

> **Built with Python, Machine Learning, and a focus on decisions that hold up in production.**
