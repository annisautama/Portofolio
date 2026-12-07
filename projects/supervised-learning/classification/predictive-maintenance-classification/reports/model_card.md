# Model Card: Machine Failure Classifier v1.0

| Field | Value |
|---|---|
| Task | Binary classification: will this machine cycle end in failure? |
| Model | `HistGradientBoostingClassifier` (tuned) + isotonic calibration (5-fold `CalibratedClassifierCV`) |
| Inputs | Product type, air & process temperature, rotational speed, torque, tool wear, plus 4 engineered physics features |
| Output | Calibrated failure probability, binary alert at cost-optimal threshold 0.06, and risk tier |
| Training data | AI4I 2020 (UCI, CC BY 4.0), stratified 80 % split (8,000 rows, 271 failures) |
| Evaluation data | Stratified 20 % hold-out (2,000 rows, 68 failures), used once |
| Artifact | `models/final_model.joblib` (`{"model", "threshold", "metadata"}`) |

## Performance (hold-out)

| Metric | @ threshold 0.06 | @ threshold 0.50 |
|---|---:|---:|
| Recall | 0.897 | 0.838 |
| Precision | 0.517 | 1.000 |
| F1 | 0.656 | 0.912 |
| PR-AUC | 0.905 | 0.905 |
| ROC-AUC | 0.981 | 0.981 |
| Brier score | 0.0054 | 0.0054 |

Recall by failure mechanism: heat dissipation 100 %, power 100 %, overstrain 100 %, tool wear 40 %, random 25 %.

## Intended use
Decision support for prioritising inspections. It does **not** replace safety interlocks or engineer judgement.

## Out of scope / caveats
* Not validated on real plant data. AI4I is synthetic, generated from physical failure rules.
* Single-cycle snapshot features only, with no temporal degradation history.
* Cost assumptions are illustrative. The threshold must be re-derived from real finance data.
* Leakage controls: failure-mode flags (`TWF/HDF/PWF/OSF/RNF`) and identifiers are excluded from features.

## Reproducibility
`python -m src.train` (headless) or run notebooks `01 → 10`. Random seed 42, 5-fold stratified CV.
