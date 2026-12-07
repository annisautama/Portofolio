# 🏭 Predictive Maintenance Classification

### Predict machine failure before it becomes production downtime.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient_Boosting-189FDD?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-FF6B35?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployment-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)

---

## ⚡ Key Results (hold-out test set)

| Result | Value |
|---|---:|
| Failures detected before they happen | **61 of 68 (89.7 % recall)** |
| PR-AUC (no-skill baseline = 0.034) | **0.905** |
| ROC-AUC | **0.981** |
| Final model | Tuned **HistGradientBoosting** + isotonic calibration |
| Estimated cost vs. reactive maintenance\* | **$680k → $190k (−72 %)** |

\* Based on illustrative cost assumptions (see [Threshold Optimization](#-threshold-optimization)).
Every number in this README comes from the executed notebooks and [`reports/final_metrics.json`](reports/final_metrics.json).

📊 Executive presentation: [slides (PDF)](reports/executive_summary_deck.pdf) · [PowerPoint (.pptx)](reports/executive_summary_deck.pptx)

📄 Business report: [Executive Summary](reports/executive_summary.md) · [Model Card](reports/model_card.md)

---

## 🚨 Business Problem

Unexpected machine failures can cause:

- 🏭 Production downtime
- 💰 Unexpected maintenance costs
- 🔧 Emergency repairs
- ⏱️ Production delays
- 📉 Reduced operational efficiency

Traditional maintenance often follows this pattern:

```text
Machine Running
      │
      ▼
Machine Problem
      │
      ▼
❌ Machine Failure
      │
      ▼
Emergency Maintenance
      │
      ▼
Production Downtime
```

### What if we could detect the risk earlier?

This project develops a **Machine Learning-based Predictive Maintenance System** that analyzes machine operating conditions and predicts the probability of machine failure before it happens.

---

# 🎯 Project Objective

The primary objective is to develop a **binary classification model** that predicts whether a machine is likely to experience failure based on its operating conditions.

```text
              MACHINE
                 │
                 ▼
        Sensor Measurements
                 │
                 ▼
        Feature Engineering
                 │
                 ▼
        Machine Learning Model
                 │
                 ▼
        Failure Probability
                 │
        ┌────────┴────────┐
        ▼                 ▼
    🟢 LOW RISK       🔴 HIGH RISK
        │                 │
        ▼                 ▼
   Keep Monitoring   Schedule Maintenance
```

### Prediction Target

| Value | Meaning |
|---|---|
| `0` | Normal Operation |
| `1` | Potential Machine Failure |

> **Goal:** Transform raw machine sensor data into an actionable maintenance risk assessment.

---

# 💡 Why Predictive Maintenance?

Instead of waiting for a machine to fail, organizations can use machine learning to identify machines that require attention.

```text
TRADITIONAL MAINTENANCE

Failure
   ↓
Repair
   ↓
Downtime
   ↓
Cost
```

```text
PREDICTIVE MAINTENANCE

Sensor Data
   ↓
ML Prediction
   ↓
Failure Risk
   ↓
Preventive Action
   ↓
Potentially Reduced Downtime
```

The model is designed as a **decision-support system** for maintenance planning.

---

# 📊 Dataset

This project uses the **AI4I 2020 Predictive Maintenance Dataset** (S. Matzka, UCI Machine Learning Repository, CC BY 4.0).

| Property | Value |
|---|---:|
| Rows (machine cycles) | 10,000 |
| Columns | 14 |
| Machine failures | 339 (**3.39 %**) |
| Missing values / duplicates | 0 / 0 |

The dataset contains machine operating measurements including:

| Feature | Description |
|---|---|
| `Type` | Product quality/type |
| `Air temperature [K]` | Air temperature |
| `Process temperature [K]` | Process temperature |
| `Rotational speed [rpm]` | Machine rotational speed |
| `Torque [Nm]` | Machine torque |
| `Tool wear [min]` | Tool usage/wear |
| `Machine failure` | Target variable |

### Target

```text
Machine failure
```

<p align="center"><img src="reports/figures/01_class_balance.png" width="60%"></p>

### Columns deliberately excluded

| Column | Reason |
|---|---|
| `UDI`, `Product ID` | Identifiers, no physical signal |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Failure-mode flags are **consequences** of the target → **target leakage** |

Using only the five failure-mode flags, with no sensor data at all, a simple decision tree already reaches
PR-AUC 0.85. That is too good to be true, and it would be useless in production, so these columns are used only
for diagnostics.

<p align="center"><img src="reports/figures/02_failure_modes.png" width="60%"></p>

---

# 🔬 End-to-End Machine Learning Pipeline

```text
┌──────────────────────────┐
│       RAW DATA           │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│   DATA VALIDATION        │
│                          │
│ • Missing Values         │
│ • Duplicates             │
│ • Data Types             │
│ • Target Validation      │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ EXPLORATORY DATA ANALYSIS│
│                          │
│ • Distributions          │
│ • Correlations           │
│ • Failure Patterns       │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│   FEATURE ENGINEERING    │
│                          │
│ • Temperature Difference │
│ • Mechanical Power       │
│ • Overstrain (Wear×Torq) │
│ • Overstrain Ratio       │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│    PREPROCESSING         │
│                          │
│ • Encoding               │
│ • Scaling                │
│ • Train/Test Split       │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│    MODEL COMPARISON      │
│                          │
│ • Dummy Baseline         │
│ • Logistic Regression    │
│ • Decision Tree          │
│ • Random Forest          │
│ • HistGradientBoosting   │
│ • XGBoost                │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ HYPERPARAMETER TUNING    │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│      FINAL MODEL         │
│                          │
│ • HistGradientBoosting   │
│ • Isotonic Calibration   │
└────────────┬─────────────┘
             │
       ┌─────┴─────┐
       ▼           ▼
   SHAP / XAI   Threshold
   Analysis     Optimization
       │           │
       └─────┬─────┘
             ▼
┌──────────────────────────┐
│  PREDICTION APPLICATION  │
│                          │
│       Streamlit          │
└──────────────────────────┘
```

---

# ⚙️ Feature Engineering

The project creates additional features to help the model capture relationships between machine operating conditions.

### 🌡️ Temperature Difference

```text
Temperature Difference
=
Process Temperature
-
Air Temperature
```

This feature helps represent the thermal condition of the machine.

### ⚙️ Mechanical Power

```text
Power [W]
=
Torque × Rotational Speed × 2π / 60
```

This represents the mechanical power of the machine, which drives power failures (PWF).

### 🛠️ Overstrain (Tool Wear × Torque)

```text
Overstrain       = Tool Wear × Torque
Overstrain Ratio = Overstrain ÷ Limit by product type   (L = 11,000 · M = 12,000 · H = 13,000)
```

A ratio above `1` means the tool is past its strain limit, which drives overstrain failures (OSF).

### 📌 Result: every feature isolates a failure mechanism

<p align="center"><img src="reports/figures/06_engineered_features.png" width="95%"></p>

| Mechanism | What the data shows |
|---|---|
| Heat dissipation (HDF) | 100 % of HDF failures: temperature difference < 8.6 K **and** speed < 1,380 rpm |
| Power (PWF) | 100 % of PWF failures fall outside the 3.5–9 kW power band, and no normal machine does |
| Overstrain (OSF) | 100 % of OSF failures have overstrain ratio > 1 |

---

# 🤖 Machine Learning Models

Several classification algorithms are evaluated.

| Model | Purpose |
|---|---|
| Dummy Classifier | Baseline |
| Logistic Regression | Linear baseline |
| Decision Tree | Non-linear interpretable model |
| Random Forest | Ensemble learning |
| HistGradientBoosting | Boosting benchmark |
| XGBoost | Advanced gradient boosting |

The models are compared using multiple classification metrics rather than relying only on accuracy.

### 📊 Model comparison: raw sensors vs. raw + engineered features

5-fold stratified cross-validation on the training set (PR-AUC):

<p align="center"><img src="reports/figures/08_model_comparison_ablation.png" width="75%"></p>

| Model | Raw sensors | Raw + engineered | Lift |
|---|---:|---:|---:|
| Dummy Classifier | 0.034 | 0.034 | – |
| Logistic Regression | 0.441 | 0.463 | +0.022 |
| Decision Tree | 0.541 | 0.809 | +0.268 |
| Random Forest | 0.744 | 0.894 | +0.150 |
| HistGradientBoosting | 0.786 | 0.893 | +0.107 |
| XGBoost | 0.780 | 0.865 | +0.085 |

> The Dummy Classifier is **96.6 % accurate** while detecting **zero** failures. That is why accuracy is not used.

### 🎛️ Hyperparameter tuning

`RandomizedSearchCV` (30 candidates × 5 folds, scoring = PR-AUC):

| Model | Tuned CV PR-AUC |
|---|---:|
| **HistGradientBoosting** | **0.907** ✅ selected |
| XGBoost | 0.876 |

Tuning added **+0.014** PR-AUC, while feature engineering added **+0.107**. Understanding the data mattered
about 8× more than tuning.

---

# 🏆 Model Performance

Evaluated **once** on the untouched 20 % hold-out test set (2,000 cycles, 68 failures).

| Metric | Final Model (threshold 0.06) | Default threshold 0.50 |
|---|---:|---:|
| Precision | **51.69%** | 100.00% |
| Recall | **89.71%** | 83.82% |
| F1 Score | **65.59%** | 91.20% |
| ROC-AUC | **98.10%** | 98.10% |
| PR-AUC | **90.53%** | 90.53% |
| Brier Score | **0.0054** | 0.0054 |

<p align="center"><img src="reports/figures/10_roc_pr_confusion.png" width="100%"></p>

### Confusion matrix (threshold 0.06)

| | Predicted Normal | Predicted Failure |
|---|---:|---:|
| **Actual Normal** | 1,875 | 57 |
| **Actual Failure** | 7 | 61 |

### Recall by failure mechanism

| Failure mechanism | Test cases | Recall |
|---|---:|---:|
| Heat dissipation (HDF) | 29 | 100 % |
| Power (PWF) | 13 | 100 % |
| Overstrain (OSF) | 16 | 100 % |
| Tool wear (TWF) | 10 | 40 % |
| Random (RNF) | 4 | 25 % |

Random failures (RNF) are unpredictable by design. Tool-wear failures are rare (46 cases in the whole dataset)
and are the main area for improvement.

### Why multiple metrics?

Predictive maintenance is an **imbalanced classification problem**, where machine failures are typically much less frequent than normal operations.

Therefore, the project evaluates:

- Precision
- Recall
- F1 Score
- ROC-AUC
- PR-AUC
- Confusion Matrix

---

# 🎯 Threshold Optimization

The default classification threshold of `0.50` is not necessarily the optimal business threshold.

The project evaluates every probability threshold from 0.02 to 0.98, using a business cost function:

| Outcome | Cost (illustrative) |
|---|---:|
| Missed failure (False Negative) | $10,000 |
| False alarm (False Positive) | $500 |
| Caught failure, planned repair (True Positive) | $1,500 |

The objective is to balance:

```text
False Negative
      VS
False Positive
```

### Why is this important?

A false negative could mean:

```text
Model Prediction
       ↓
    NORMAL
       ↓
Actual Machine Failure
       ↓
Unexpected Downtime
```

While a false positive could mean:

```text
Model Prediction
       ↓
   HIGH RISK
       ↓
Actual Machine Normal
       ↓
Additional Inspection
```

In a real manufacturing environment, the optimal threshold should be selected based on the relative cost of these outcomes.

### 📌 Result

| | Value |
|---|---:|
| Theoretical optimum `p* = C_FP / (C_FP + C_FN − C_TP)` | 0.056 |
| Empirical optimum (out-of-fold **training** predictions) | **0.06** |

The two agree, which confirms that the calibrated probabilities can be trusted. The threshold was chosen on
training data only, so the test set stayed unseen.

<p align="center"><img src="reports/figures/11_calibration.png" width="40%"> <img src="reports/figures/12_cost_curve.png" width="58%"></p>

| Strategy | Total cost on test set |
|---|---:|
| Reactive maintenance (no model) | $680,000 |
| Model @ default threshold 0.50 | $195,500 |
| **Model @ cost-optimal threshold 0.06** | **$190,000** |

The model beats reactive maintenance at **every** threshold. The cost curve is flat because the scores are well
separated, so the system is robust to the exact threshold choice.

### Sensitivity to cost assumptions

| Cost of a missed failure | Optimal threshold | Recall | Precision |
|---:|---:|---:|---:|
| $2,000 | 0.35 | 83.8 % | 100 % |
| $5,000 | 0.21 | 83.8 % | 98.3 % |
| **$10,000** | **0.06** | **89.7 %** | **51.7 %** |
| $20,000 | 0.02 | 95.6 % | 33.5 % |

---

# 🔍 Explainable AI

A machine learning system should not only answer:

> **"Will the machine fail?"**

It should also help answer:

> **"Why does the model think the machine is at risk?"**

This project uses **SHAP** and feature importance techniques to analyze model behavior.

Global feature importance (mean |SHAP value| on the test set):

```text
Rotational Speed     ██████████  0.55
Tool Wear            ██████████  0.54
Temperature Diff.    ████████    0.41
Torque               ███████     0.41
Mechanical Power     ██████      0.36
Overstrain Ratio     █████       0.29
```

<p align="center"><img src="reports/figures/13_shap_summary.png" width="48%"> <img src="reports/figures/16_shap_waterfall.png" width="48%"></p>

<p align="center"><img src="reports/figures/15_shap_dependence.png" width="95%"></p>

The learned effects match the physics: a U-shape on power, a jump once the overstrain ratio passes 1, and higher
risk at small temperature differences. The model learned real failure mechanisms rather than artefacts.

This makes the model more interpretable and useful as a maintenance decision-support system.

---

# 🖥️ Interactive Streamlit Dashboard

The final model is exposed through an interactive web application.

### Machine Input

```text
┌─────────────────────────────────────────┐
│       🏭 MACHINE PARAMETERS              │
├─────────────────────────────────────────┤
│                                         │
│ Product Type        [ M ▼ ]             │
│                                         │
│ Air Temperature     [ 300.0 ] K         │
│                                         │
│ Process Temperature [ 310.0 ] K         │
│                                         │
│ Rotational Speed    [ 1200 ] RPM        │
│                                         │
│ Torque              [ 70.0 ] Nm         │
│                                         │
│ Tool Wear           [ 200 ] min         │
│                                         │
│       [ 🔮 PREDICT FAILURE ]            │
└─────────────────────────────────────────┘
```

### Prediction Result

```text
┌─────────────────────────────────────────┐
│         MACHINE RISK ASSESSMENT         │
├─────────────────────────────────────────┤
│                                         │
│             🔴 HIGH RISK                │
│                                         │
│               100.0%                    │
│           Failure Probability           │
│                                         │
│ Recommended Action:                     │
│ Prioritise maintenance at the next      │
│ safe window                             │
│                                         │
└─────────────────────────────────────────┘
```

> The result above is the actual output of the app for these inputs. At 1,200 rpm and 70 Nm, wear × torque =
> 14,000, which is above the 12,000 overstrain limit for type M.

---

# 🚦 Risk Classification

The application converts model probability into an easier-to-understand risk level.

```text
0%              40%              70%             100%
│────────────────│────────────────│────────────────│
      🟢 LOW           🟡 MEDIUM         🔴 HIGH
```

| Probability | Risk Level | Suggested Action |
|---:|---|---|
| `< 40%` | 🟢 Low | Continue monitoring |
| `40–70%` | 🟡 Medium | Schedule inspection |
| `> 70%` | 🔴 High | Prioritize maintenance |

In addition, any machine at or above the **cost-optimal alert threshold of 6 %** triggers an inspection alert.

> On the test set the calibrated scores are strongly polarised: 1,943 machines are LOW (observed failure rate
> 0.6 %), 57 are HIGH (observed failure rate 100 %), and none fall in the MEDIUM band.
> The thresholds are configurable in [`src/config.py`](src/config.py) and should ultimately be calibrated using
> real operational and maintenance costs.

---

# 💼 Business Impact

The system is designed to support:

| | Reactive maintenance | With the model |
|---|---:|---:|
| Failures caught in advance | 0 / 68 | **61 / 68** |
| Inspection alerts per 1,000 cycles | 0 | 59 |
| Alerts that are real failures | – | 52 % |
| Estimated total cost (test set) | $680k | **$190k (−72 %)** |

### 🏭 Production

Identify machines that may require attention before unexpected downtime.

### 🔧 Maintenance

Help maintenance teams prioritize machines for inspection.

### 💰 Cost Control

Potentially reduce emergency maintenance and unplanned downtime.

### 📦 Resource Planning

Support technician and spare-part planning.

### 📈 Decision Making

Transform raw sensor measurements into actionable risk information.

---

# 🧪 Model Validation

The project includes:

- ✅ Train/Test Split
- ✅ Stratified Sampling
- ✅ Cross-Validation
- ✅ Baseline Model
- ✅ Model Comparison
- ✅ Hyperparameter Tuning
- ✅ Confusion Matrix
- ✅ ROC Curve
- ✅ Precision-Recall Curve
- ✅ Threshold Optimization
- ✅ Feature Importance
- ✅ SHAP Explainability
- ✅ Target Leakage Check
- ✅ Feature Ablation (raw vs. engineered)
- ✅ Probability Calibration
- ✅ Cost-Sensitivity Analysis
- ✅ Error Analysis by Failure Mechanism

---

# 📁 Project Structure

```text
predictive-maintenance-classification/
│
├── 📄 README.md
├── 📄 requirements.txt
├── 📄 requirements-app.txt
├── 📄 setup.py
├── 🐳 Dockerfile
├── 🐳 docker-compose.yml
├── 📄 .gitignore
│
├── 📂 data/
│   ├── raw/
│   │   └── ai4i2020.csv
│   └── processed/
│
├── 📂 notebooks/
│   ├── 01_data_loading_validation.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_baseline_models.ipynb
│   ├── 06_model_comparison.ipynb
│   ├── 07_hyperparameter_tuning.ipynb
│   ├── 08_model_evaluation.ipynb
│   ├── 09_shap_explainability.ipynb
│   └── 10_final_model_pipeline.ipynb
│
├── 📂 src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   ├── threshold.py
│   └── predict.py
│
├── 📂 models/
│   ├── tuned_best_pipeline.joblib
│   └── final_model.joblib
│
├── 📂 reports/
│   ├── figures/
│   ├── executive_summary.md
│   ├── executive_summary_deck.pptx
│   ├── executive_summary_deck.pdf
│   ├── model_card.md
│   ├── data_validation.json
│   ├── baseline_models.csv
│   ├── model_comparison.csv
│   ├── tuning_results.json
│   ├── cost_sensitivity.csv
│   └── final_metrics.json
│
├── 📂 app/
│   └── app.py
│
└── 📂 tests/
    ├── conftest.py
    ├── test_data.py
    ├── test_features.py
    └── test_prediction.py
```

CI runs from the repository root: `.github/workflows/predictive-maintenance-tests.yml`.

---

# 🧰 Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Deployment | Streamlit |
| Model Serialization | Joblib |
| Testing | Pytest |
| Containerization | Docker |
| Version Control | Git, GitHub |
| CI/CD | GitHub Actions |

---

# 🚀 Getting Started

## 1. Clone the Repository

```bash
git clone https://github.com/annisautama/Portofolio.git

cd Portofolio/projects/supervised-learning/classification/predictive-maintenance-classification
```

## 2. Create Virtual Environment

### Windows

```bash
python -m venv .venv

.venv\Scripts\activate
```

### macOS / Linux

```bash
python -m venv .venv

source .venv/bin/activate
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 4. Run Jupyter Notebook

```bash
jupyter notebook
```

Run notebooks sequentially:

```text
01 → 02 → 03 → 04 → 05
              ↓
06 → 07 → 08 → 09 → 10
```

Or re-train the whole pipeline headless:

```bash
python -m src.train
```

## 5. Run Streamlit Application

```bash
streamlit run app/app.py
```

---

# 🐳 Docker

Build the image:

```bash
docker build -t predictive-maintenance .
```

Run the application:

```bash
docker run -p 8501:8501 predictive-maintenance
```

---

# 🧪 Run Tests

```bash
pytest
```

Tests cover:

- Dataset loading
- Target validation
- Feature engineering
- Prediction pipeline
- Cost-based threshold logic

> `models/final_model.joblib` was saved with scikit-learn 1.9.1, which `requirements-app.txt` pins. If you use
> another version, re-train with `python -m src.train`.

---

# 📚 Project Notebooks

| Notebook | Focus |
|---|---|
| `01_data_loading_validation` | Dataset loading & validation |
| `02_exploratory_data_analysis` | EDA & visualization |
| `03_data_preprocessing` | Cleaning & preprocessing |
| `04_feature_engineering` | Domain-based feature creation |
| `05_baseline_models` | Baseline classification |
| `06_model_comparison` | Model benchmarking |
| `07_hyperparameter_tuning` | Model optimization |
| `08_model_evaluation` | Final evaluation |
| `09_shap_explainability` | Explainable AI |
| `10_final_model_pipeline` | Final ML pipeline |

---

# 🔮 Future Improvements

### Version 2

- 📡 Real-time sensor streaming
- 📈 Time-series modeling
- 🚨 Anomaly detection
- 📊 Model monitoring
- 🔄 Data drift detection

### Version 3

- MLflow experiment tracking
- REST API
- Cloud deployment
- Automated model retraining
- Maintenance scheduling optimization

### Advanced Modeling

```text
LSTM
Transformer
Temporal CNN
Autoencoder
Survival Analysis
Time-to-Failure Prediction
```

---

# ⚠️ Limitations

This project uses a public predictive maintenance dataset.

Therefore:

- AI4I is a **synthetic** dataset generated from physical failure rules, so real-world performance will be lower.
- The dataset may not represent every real manufacturing environment.
- Model performance may change when applied to real industrial sensor data.
- Tool-wear failures are detected only 40 % of the time, and random failures cannot be predicted from sensors.
- Probabilities are calibrated on this dataset and must be re-calibrated on real plant data.
- Maintenance decisions should involve domain experts.
- The cost figures are illustrative. Risk thresholds should be determined using actual business costs.

This project should therefore be considered a **proof-of-concept decision-support system**, rather than a production safety system.

---

# ⭐ Portfolio Highlights

This project demonstrates an end-to-end Machine Learning workflow:

```text
DATA
 │
 ▼
EDA
 │
 ▼
FEATURE ENGINEERING
 │
 ▼
MACHINE LEARNING
 │
 ▼
MODEL OPTIMIZATION
 │
 ▼
EVALUATION
 │
 ▼
EXPLAINABLE AI
 │
 ▼
DEPLOYMENT
 │
 ▼
BUSINESS DECISION
```

### Key Skills Demonstrated

- 📊 Exploratory Data Analysis
- ⚙️ Feature Engineering
- 🤖 Binary Classification
- ⚖️ Imbalanced Classification
- 🏆 Model Selection
- 🎯 Hyperparameter Optimization
- 📈 Threshold Optimization
- 🔍 Explainable AI
- 🧪 Model Testing
- 🚀 Streamlit Deployment
- 🐳 Docker
- ⚙️ CI/CD Fundamentals

---

# 👨‍💻 Author

## Annisa Utama Berliana

Interested in:

`Machine Learning` · `Predictive Analytics` · `Explainable AI` · `MLOps` · `Data-driven Decision Making` . `Agentic AI` . `AI Engineering` . `Deep Learning`

---

## ⭐ If You Find This Project Interesting

Feel free to explore the notebooks, experiment with the models, and extend the system to other predictive maintenance scenarios.

> **Built with Python, Machine Learning, and a focus on solving real-world problems.**
