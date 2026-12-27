# 🧭 Classification

### How a data scientist turns "predict a label" into a decision the business can trust.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Gradient Boosting](https://img.shields.io/badge/XGBoost_%7C_LightGBM-Gradient_Boosting-189FDD?style=for-the-badge)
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

The project below answers these questions on a binary failure classifier with a rare positive class.

> Looking for insurance pricing? Claim frequency is a **count**, so the telematics project lives under
> [📈 Regression](../regression/telematics-motor-pricing/).

---

## 📂 Project

| | 🏭 [Predictive Maintenance](predictive-maintenance-classification/) |
|---|---|
| **Question** | Will this machine cycle end in failure? |
| **Task** | Binary, rare positive class (3.4 %) |
| **Data** | AI4I 2020: 10,000 machine cycles |
| **Unit of independence** | One cycle (rows are independent) |
| **Validation** | Stratified hold-out + 5-fold CV |
| **Selection metric** | PR-AUC |
| **Final model** | Tuned HistGradientBoosting + isotonic calibration |
| **Decision layer** | Cost-optimal threshold (0.06) |
| **Headline** | 61 of 68 failures caught (89.7 % recall), PR-AUC 0.905 |
| **Verdict** | Ready for a shadow-mode pilot |
| **Deck** | [PDF](predictive-maintenance-classification/reports/executive_summary_deck.pdf) |

---

# 🔬 The Classification Workflow

Each step is a decision, and each decision is written down with evidence.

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

| | Predictive Maintenance |
|---|---|
| Row | One machine cycle |
| Independent unit | The row itself |
| Label type | Binary: did the cycle end in failure? |
| Business output | Failure probability → inspect or not |

Getting this wrong silently breaks everything downstream: if the same machine, customer or synthetic neighbour sits on
both sides of the split, the test score measures memory, not prediction.

> **Principle:** the unit of the evaluation split must be the unit the model will meet in production.
> New machines' cycles → split by row. Synthetic or repeated records → split by neighbourhood, customer or time.

---

# 2️⃣ Audit the Data Before Modelling

Most failures in production classification come from the data, not the algorithm. The audit found an issue that
would have produced impressive and wrong numbers.

### 🚨 Target leakage (Predictive Maintenance)

The dataset ships five failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`). They are **consequences** of a failure,
only known after it happens. With only those flags and no sensor data, a decision tree reaches **PR-AUC 0.85**.
They were removed from the features and kept for diagnostics only.

<p align="center">
<img src="predictive-maintenance-classification/reports/figures/02_failure_modes.png" width="55%">
</p>

> **Principle:** ask "could this column exist at prediction time?" and "where did this label come from?" for every
> column and every label. A result that is too good to be true usually is.

---

# 3️⃣ Choose the Validation Before the Model

The validation design decides whether the reported number will hold in production. It matters more than the choice
of algorithm.

| Design | Why |
|---|---|
| Stratified 80/20 hold-out, 5-fold stratified CV on train, test touched **once** | Rows are independent; stratification keeps 3.4 % failures in every fold |

Rows here are independent machine cycles, so a stratified split is honest. With repeated machines or time order it
would not be: the split must then keep each machine, or each period, on one side.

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
| **Brier score / calibration curve** | Probabilities are used as probabilities | Predictive Maintenance |

> **Principle:** pick the metric from the decision backwards. Report several metrics, and select on one.

---

# 5️⃣ Model: Baseline First, Ablate Features, Tune Last

The project compares a **Dummy** baseline, a **linear** model, a **tree**, and **ensembles / gradient boosting** on
identical folds, with and without engineered features.

### ⚙️ Feature engineering

| | Predictive Maintenance |
|---|---|
| Engineered features | Temperature gap, mechanical power, overstrain (wear × torque) |
| Effect | **+0.107 PR-AUC** for the selected model (0.786 → 0.893) |
| Why | The features encode the **physical rules that generate failures** |

<p align="center">
<img src="predictive-maintenance-classification/reports/figures/08_model_comparison_ablation.png" width="60%">
</p>

The lesson is not "feature engineering always helps" or "it never helps". **Features help when they encode the
mechanism that produces the label.**

### 🎛️ Tuning comes last

| Gain from features | Gain from tuning |
|---:|---:|
| +0.107 PR-AUC | +0.014 PR-AUC |

Understanding the data mattered about **8×** more than tuning.

### ⚖️ Class imbalance

Predictive Maintenance uses **class weights** (`class_weight="balanced"`, `scale_pos_weight`) instead of resampling,
so validation folds keep the real class mix; the decision threshold, not the resampling, decides how aggressive the
model is. Resampling such as SMOTE also creates near-copies of rows, which leak into the test set unless the split
keeps them together.

---

# 6️⃣ Calibrate, Then Check It Actually Worked

A probability of 0.07 should mean that about 7 in 100 such cases are positive.

| | Predictive Maintenance |
|---|---|
| Method | Isotonic, 5-fold, inside the training set |
| Result | Brier 0.0054; cost-optimal threshold 0.06 matches the theoretical 0.056 |
| Decision | ✅ Ship calibrated |

<p align="center">
<img src="predictive-maintenance-classification/reports/figures/11_calibration.png" width="45%">
</p>

> **Principle:** calibration is a hypothesis to test, not a step to apply. Check it overall, by score decile and by
> segment: a model can be calibrated on average and still be wrong for whole groups.

---

# 7️⃣ Turn Probabilities into Decisions

A classifier does not make decisions. A **decision rule** applied to its probabilities does, and that rule should be
derived from the cost of each error.

### 🏭 Cost-optimal threshold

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

<p align="center">
<img src="predictive-maintenance-classification/reports/figures/12_cost_curve.png" width="55%">
</p>

> **Principle:** the threshold is a business parameter. Make the cost assumptions explicit, show the sensitivity, and
> choose the threshold on training data so the test set stays honest.

---

# 8️⃣ Explain: Did the Model Learn the Mechanism?

Explanations do two different jobs: **validating** the model and **governing** it.

| | Predictive Maintenance |
|---|---|
| Tool | SHAP |
| Top drivers | Rotational speed, tool wear, temperature gap, torque, power |
| What it confirmed | U-shaped risk on power, a jump once overstrain passes 1: **the physics of failure** |

<p align="center">
<img src="predictive-maintenance-classification/reports/figures/15_shap_dependence.png" width="95%">
</p>

> **Principle:** explanations describe the model, not causality. Use them to catch artefacts and to surface ethical
> and regulatory risks early.

---

# 9️⃣ Ship Responsibly

The project is packaged so the model is reproducible, testable and explainable to a non-technical owner.

| Component | Predictive Maintenance |
|---|---|
| Reusable code | `src/` package: settings, data, features, models, training, evaluation, decision layer |
| Notebooks | Executed end-to-end, every number in the README comes from them |
| Tests | `pytest`: data contracts, metrics, decision rules, model outputs |
| CI | GitHub Actions on every push |
| App | Streamlit risk card |
| Container | Docker + docker-compose |
| Communication | Executive summary, model card, slide deck |

### ⚠️ Stating the limits is part of the deliverable

| Must not be used for | Before scaling |
|---|---|
| Unsupervised automatic shutdowns; real plants without re-calibration | Shadow mode on plant data, tool-wear model, cost review with Finance |

---

# 🧠 Classification Playbook

The checklist the project was built against.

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
| Leakage can hide in plain sight | Failure-mode flags alone: PR-AUC 0.85 |
| Accuracy hides failure | 96.6 % accuracy with zero failures caught |
| Domain features beat tuning | +0.107 vs. +0.014 PR-AUC |
| Calibration must be tested, not assumed | Brier 0.0054; empirical threshold 0.06 vs theoretical 0.056 |
| Decision rules come from costs | $680k → $190k with a cost-optimal threshold |
| Honest limits build trust | The project states what the model must not be used for |

---

# 🧰 Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data | pandas, NumPy |
| Modelling | scikit-learn, XGBoost, LightGBM |
| Evaluation | scikit-learn metrics, custom cost metrics |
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

Start with the project's executive summary deck, then follow the notebooks in order to see each decision being
made with evidence.

> **Built with Python, Machine Learning, and a focus on decisions that hold up in production.**
