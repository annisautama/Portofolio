# Executive Summary: Cloud Cost Forecasting and Anomaly Detection

**Audience:** Head of Platform / Cloud Engineering, FinOps lead, Finance (budget owner), CTO
**Decision requested:** approve a 90-day shadow pilot on real billing data (AWS Cost and Usage Report) for
1- and 7-day forecasts and daily anomaly alerts. Monthly budgets stay on the current run-rate method for now.

---

## 1. The questions

1. **How much will we spend tomorrow, next week and next month**, per team and in total, and how sure are we?
2. **Is today's spend normal?** Can we catch forgotten resources, runaway jobs, data-transfer spikes and pricing
   errors within a day instead of at the end of the month?

## 2. The answers, in one line each

- **Short-term forecasting: yes.** Next-day and next-week company spend are forecast within about **3 %**, 35–56 %
  less error than the seasonal methods teams use today, with honest 90 % ranges.
- **Month-ahead budgets: not yet better than the run-rate.** The simple 28-day run-rate stays the budget figure;
  the ML forecast runs next to it as a challenger.
- **Anomaly detection: yes, with an alert-volume trade-off.** All 12 incidents of 2024 were caught, and **63 %** of
  their cost could have been avoided, versus 16 % with the usual "spend above k × average" rule.

## 3. What we built

| Component | Description |
|---|---|
| Data | Simulated 3-year cloud estate: 8 workloads, 3 contracted price changes, seasonality, 36 labelled incidents |
| Forecaster | LightGBM, one model per horizon (1, 7, 30 days), per workload and in total |
| Uncertainty | 90 % prediction intervals calibrated per workload (conformal prediction) |
| Anomaly detection | 3 specialised detectors combined: "more than expected", "paying more for the same usage", "one cost component jumps" |
| Delivery | Python package, REST API, dashboard, MLflow tracking and registry, Docker, automated tests and CI |

**Why simulated data:** real billing exports are confidential and never tell you which days were incidents or what
the "true" uncertainty was. Simulation makes both measurable. The pilot (section 7) is how we confirm the results on
real data.

## 4. Key results (test period Jul – Dec 2024, never used for any design choice)

| Metric | Result | Today's practice |
|---|---:|---:|
| Next-day company spend, error (WAPE) | **3.0 %** | 6.9 % (same weekday last week) |
| Next-week company spend, error | **3.1 %** | 4.7 % |
| Next-week error per team | **5.7 %** | 8.2 % |
| Month-ahead spend, error | 2.7 % | **2.0 %** (28-day run-rate) |
| 90 % range actually containing the outcome | **90.8 %** (1 and 7 days) | – |
| Incidents detected | **12 / 12** | 4 / 12 (rule of thumb) |
| Incident cost avoidable with next-day action | **63 %** ($13.6k of $21.6k) | 16 % |
| False alert-days per month (8 workloads) | 7.2 | 0.4 |

## 5. What makes these numbers trustworthy

1. **No look-ahead.** Forecasts use only what is known at the end of the day. A version that used the next day's
   usage looked twice as accurate in testing and was rejected, because it could never run in production.
2. **Realistic testing.** Models were selected on a year of monthly back-tests and evaluated once on six untouched months.
   We report where the model lost (month-ahead), not only where it won.
3. **Honest uncertainty.** Ranges were calibrated on out-of-sample errors; the "sharper" quantile-regression ranges
   contained the outcome only 67–83 % of the time and were rejected.
4. **Measured business value.** Avoidable cost is counted only after the first alert, assuming a fix the next day.

## 6. Risks and how we manage them

| Risk | Mitigation |
|---|---|
| Results come from simulated data | 90-day shadow pilot on real billing data before any action is automated |
| Alert fatigue (≈ 2 false alerts per week) | One alert per incident (deduplication); re-tune thresholds on pilot data; owners per workload |
| Month-ahead ML is biased after cost-level changes | Run-rate stays champion; ML promoted only after two winning quarters |
| Uneven ranges for some teams (storage, CI/CD) | Rolling recalibration; report coverage per team monthly |
| Price changes not entered in the contract schedule | Contract calendar owned by FinOps, checked in the data contract |

## 7. Recommendation and roadmap

| Phase | Scope | Exit criterion |
|---|---|---|
| **1. Shadow pilot (weeks 1–6)** | Connect Cost and Usage Report; forecasts and alerts computed, not sent | Next-week error ≤ 5 % company level; data contract green |
| **2. Alerts live (weeks 7–12)** | Daily alerts to FinOps and workload owners, deduplicated | ≥ 75 % of confirmed incidents caught, ≤ 1 false alert per working day |
| **3. Budgets (next quarter)** | Publish ML month-ahead forecast next to the run-rate | Promote ML only if it wins two consecutive quarters |

---

*Details:* [README](../README.md) · [Model Card](model_card.md) · [Slides](executive_summary_deck.pdf) ·
[Final metrics](final_metrics.json)
