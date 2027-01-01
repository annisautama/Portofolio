# Model Card: Cloud Cost Forecaster and Anomaly Detector

## Model details

| Item | Value |
|---|---|
| Task | Direct multi-horizon regression: cost of the next 1, 7 and 30 days per workload, made at the end of day *t* |
| Algorithm | LightGBM, one global model per horizon across 8 workloads |
| Configuration | 1 and 7 days: target = cost / (h × 7-day mean), L1 loss · 30 days: dollar target, L2 loss |
| Tuning | Random search, 13 candidates per horizon, scored by company-level WAPE in a rolling-origin backtest |
| Inputs | 26 origin-time features (cost lags and rolling statistics, usage history, target-window calendar, contracted price factor) + workload |
| Outputs | Point forecast, 90 % interval (per-workload split conformal), company total with its own interval |
| Production method | ML for 1 and 7 days; **28-day run-rate for 30 days** (ML is a challenger) |
| Anomaly detector | Forecast residual ∨ effective-rate residual ∨ component z-score, thresholds 8.5 / 4.0 / 4.5 |
| Artifacts | `models/forecaster.joblib`, `models/anomaly_detector.joblib` (scikit-learn 1.9.1, LightGBM 4.7.0) |
| Registry | MLflow, registered model `cloud-cost-forecaster` |
| Author | Annisa Utama Berliana |

## Intended use

- **In scope:** short-term spend forecasts for platform and FinOps teams, a reference month-ahead forecast next to
  the run-rate, daily anomaly alerts with likely drivers for human review.
- **Out of scope:** automatic shutdown of resources, automatic budget commitments or purchase of savings plans,
  use on cloud estates with very different structure without re-training and re-validation.

## Training data

Synthetic, reproducible (`python -m src.data.generate_data`, seed 42): 8 workloads, 2022-01-01 to 2024-12-31,
8,768 workload-days after removing 24 re-ingested rows. Includes growth, weekly and month-end seasonality,
Black Friday and holiday freeze, three contracted price changes, one unannounced operational change, and 36 incidents
with exact excess cost (1.5 % of spend). Training data: up to 2024-06-30. Incident labels are never used as features.

## Evaluation

**Backtest:** monthly rolling origins Jul 2023 – Jun 2024, expanding window, purge gap = horizon.
**Test:** Jul – Dec 2024, evaluated once.

| Test metric | 1 day | 7 days | 30 days |
|---|---:|---:|---:|
| Company WAPE, model | 3.04 % | 3.07 % | 2.66 % |
| Company WAPE, seasonal naive | 6.93 % | 4.73 % | 2.03 % |
| Company WAPE, 28-day run-rate | 9.06 % | 3.56 % | 2.03 % |
| Workload WAPE, model | 5.94 % | 5.66 % | 8.57 % |
| Company MASE | 0.44 | 0.65 | 1.31 |
| Company bias | −0.37 % | −0.18 % | −2.00 % |
| 90 % interval coverage (per workload) | 90.8 % | 90.8 % | 85.8 % |

Leakage check: adding the target day's usage cuts backtest workload WAPE from 7.3 % to 3.6 %. Such features are
excluded; a unit test verifies that no feature changes when values after the origin change.

**Anomaly detection, 2024 (walk-forward, thresholds tuned on 2023-H2):** 12 / 12 incidents detected,
precision 33 % (alert-days), 7.2 false alert-days per month across 8 workloads, median delay 0 days,
63 % of incident excess cost avoidable with next-day action.

## Explainability

SHAP (7-day model): momentum (`lag_1_rel`, `trend_28_vs_7`), cost mix (`share_storage_cost`), recent scale-out
(`instance_change_7`) and target-window calendar (month end, holiday freeze) dominate. Weekend share and the
contracted price factor are constant in the test half-year and therefore carry no signal there.

## Limitations

- Synthetic data: results must be confirmed on real billing exports (credits, refunds, tax, late adjustments).
- 30-day ML is biased for workloads whose cost level changed (ml-training +18 %, storage-archive +10 %, web-api −9 %)
  and over the holiday freeze (ci-cd −16 %, dev-test −12 %).
- Interval coverage is uneven at 7 days (storage-archive 84 %, ci-cd 79 %) and low at 30 days for freeze-affected
  workloads.
- Anomaly thresholds were tuned on 6 incidents; false alerts exceeded the planned budget (7.2 vs 4 per month).
- Price changes must be entered in the contract schedule (`src/config.py`) to be used as known-future covariates.

## Monitoring and maintenance

- Weekly: company and per-workload WAPE and bias by horizon; interval coverage per workload.
- Monthly: re-fit (expanding window), recalibrate conformal intervals, champion / challenger comparison at 30 days.
- Per alert: owner feedback (true incident / false alarm) to re-tune thresholds.
- `pytest` (16 tests) and CI on every change (`.github/workflows/cloud-cost-forecasting-tests.yml`).
