# Model Card: Telematics Claims Frequency and Tariff Card (Part 2)

## Model details

| Item | Value |
|---|---|
| Task | Expected claim count per policy-year (Poisson, exposure offset); severity (gamma); pure premium = frequency × severity |
| Final frequency model | LightGBM, Poisson objective, `init_score` = log(exposure) + intercept, early stopping, balance factor on validation; **no gender** |
| Transparent tariff | Poisson GLM (statsmodels) with traditional + usage + near-miss factors, exported as `models/telematics_tariff_card.json` |
| Severity | LightGBM gamma objective, weighted by claim count |
| Artifacts | `models/claims_frequency.joblib` (GLM coefficients, final LightGBM, severity model; 643 KB) |
| Author | Annisa Utama Berliana |

## Intended use

- **In scope:** risk ranking and segmentation, underwriting review, telematics pilot design, coaching target selection,
  pricing research within OJK tariff bands, and the actuarial demonstration of the value of telematics.
- **Out of scope:** pricing real Indonesian policies before re-fitting on local claims; any decision on individuals
  without actuarial and compliance review.

## Training data

So, Boucher & Valdez (2021): 100,000 synthetic policies, 86,024 policy-years, 4,494 claims. The portfolio is synthetic
(SMOTE + neural network) and based on a Canadian book. Claimants cluster in feature space, so evaluation is
**5-fold cross-validation grouped by 1,000 K-Means clusters**.

## Evaluation (out-of-fold, all 100,000 policies)

| Model | Poisson deviance | Gini |
|---|---:|---:|
| GLM, traditional factors | 0.3122 | 0.265 |
| GLM, + telematics (tariff card) | 0.2712 | 0.558 |
| **LightGBM, + telematics, no gender (final)** | **0.2633** | **0.584** |

- Gini gain from telematics: +0.293 (cluster bootstrap 95 % CI 0.263 to 0.323).
- Decile calibration: observed / expected between 0.89 and 1.11. Riskiest / safest decile frequency: ×53.
- Severity gamma deviance: null 1.398, GLM 1.308, LightGBM 1.265. Pure premium Gini 0.432 → 0.626.

## Fairness and governance

- Gender is excluded: it is not significant (LR test p = 0.63 traditional, 0.40 telematics) and removing it costs nothing.
- Credit score is not generally available in Indonesia. The Indonesia-feasible model loses 0.013 Gini without it.
- Telematics is personal data under **UU No. 27/2022 (PDP)**: explicit consent, purpose limitation and the right to
  withdraw are needed. Location-derived variables (territory) need a review for indirect discrimination.

## Limitations

- Synthetic and Canadian: relative effects transfer more safely than levels. Motorcycles, Indonesian traffic and repair
  costs are not represented.
- Telematics and claims are from the same period. A production tariff must use prior-period driving.
- Likelihood-ratio p-values are optimistic under the SMOTE structure. Model comparisons use the cluster bootstrap.
- The OJK band (3.82-4.20 %) is one published example; verify the category and *wilayah* before use.

## Maintenance

- `pytest` (23 tests, 10 for Part 2): metrics, GLM recovery of a known effect, the tariff card equals the GLM,
  balance property, OJK band bounds, adverse selection.
- Re-run the study with `python -m src.claims.train` (about 4 minutes).

---

# Model Card: UBI Driver Risk Classifier (Part 1)

## Model details

| Item | Value |
|---|---|
| Type | Multiclass classifier (4 ordinal risk levels), scored per second, aggregated per trip |
| Algorithm | CatBoost, `auto_class_weights="Balanced"`, tuned with `RandomizedSearchCV` (15 candidates × 4 trip folds, log-loss) |
| Pipeline | Median imputation → standard scaling → CatBoost |
| Inputs | 14 raw signals: speed, rpm, acceleration, throttle position, engine temperature, engine load, heart rate, weather code, visibility, precipitation, accidents at location, road design speed, accident time context, hour of day |
| Outputs | P(Low, Medium, High, Very High) per second; trip UBI score = 100 · E[risk level] / 3; tier |
| Calibration | None (tested and rejected, see below) |
| Artifact | `models/final_model.joblib` (scikit-learn 1.9.1, CatBoost 1.2.10) |
| Author | Annisa Utama Berliana |

## Intended use

- **In scope:** ranking trips and drivers by relative risk, tiering for safety coaching, portfolio monitoring, research.
- **Out of scope:** setting or changing insurance premiums, claim decisions, any automated decision about an
  individual without human review.

## Training data

POLIDriving (Marcillo et al., 2024), Quito, Ecuador; 1 Hz data from an OBD-II scanner, GPS, a heart-rate monitor,
weather and road context.

- 4 labeled trips (33,319 seconds) after quarantining `furious_2`, an exact duplicate of `yolanda_1`.
- Class mix: Low 66 %, Medium 26 %, High 6 %, Very High 1.5 %.
- Labels: 1,980 expert-verified seeds propagated semi-supervised to all seconds. They are a proxy of accident risk,
  not claims.
- 97 % of Very High seconds and 72 % of High seconds come from one synthetic driver (`furious_1`).

## Evaluation

Leave-one-trip-out, out-of-fold. Every number is for a trip the model did not train on.

| Metric | All seconds | Expert-verified seconds |
|---|---:|---:|
| Macro F1 | 0.479 | 0.403 |
| Weighted F1 | 0.806 | 0.404 |
| Balanced accuracy | 0.482 | 0.467 |
| Multiclass ROC-AUC (OvR) | 0.917 | 0.811 |
| Elevated-risk ROC-AUC | 0.925 | 0.922 |
| Log-loss | 0.522 | 1.347 |
| Trip ranking (Spearman, 4 trips) | 1.00 | – |

Per class (all seconds): Low F1 0.91, Medium 0.70, High 0.30, Very High 0.004 (recall 0.2 %).

**Calibration test** (nested, calibrator fitted on the other trips): log-loss uncalibrated 0.522, isotonic 0.814,
sigmoid 0.759. Calibration does not transfer with 3 fitting trips.

**Cost-sensitive decisions** (cost matrix in `src/config.py`): under-estimated elevated-risk seconds fall from
79 % to 54 %, while seconds flagged High+ rise from 4.3 % to 12.5 %.

## Explainability

SHAP (CatBoost `ShapValues`): heart rate is the strongest driver of elevated-risk predictions, followed by visibility,
precipitation and speed. Harsh braking and acceleration contribute little, which matches how the labels were
generated. SHAP describes the model, not causes of accidents.

## Ethical considerations

- **Health data:** heart rate is special-category personal data in many jurisdictions. It requires explicit consent and
  should be limited to real-time safety use.
- **Fairness:** weather, road and time-of-day features are outside the driver's control. Any pricing use needs a
  fairness review and a behaviour-only model.
- **Geography and sample:** one city, few vehicles, 3 real drivers. Results may not generalise.

## Limitations

- 4 independent trips: confidence intervals on every metric are wide.
- Very High cannot be identified for new drivers.
- Predicted trip scores are compressed toward the middle compared with label-based scores.
- The final model is trained on all 4 trips; in-sample scores (for example in the app) look better than out-of-fold scores.

## Maintenance

- `pytest` (13 of the 23 tests): causality of features, cost-sensitive decisions, prediction contract.
- CI: `.github/workflows/ubi-driver-risk-tests.yml`.
- Re-train with `python -m src.train`. Re-validate whenever new drivers or outcome labels arrive.
