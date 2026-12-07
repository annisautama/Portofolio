# Model Card: UBI Driver Risk Classifier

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

- `pytest` (13 tests): causality of features, cost-sensitive decisions, prediction contract.
- CI: `.github/workflows/ubi-driver-risk-tests.yml`.
- Re-train with `python -m src.train`. Re-validate whenever new drivers or outcome labels arrive.
