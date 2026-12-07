# Executive Summary: Predictive Maintenance Model

**Audience:** Head of Operations, Maintenance Lead, Plant Finance
**Status:** Proof of concept, validated on the public AI4I 2020 dataset (10,000 machine cycles)
**Slides:** [executive_summary_deck.pdf](executive_summary_deck.pdf) · [executive_summary_deck.pptx](executive_summary_deck.pptx)

---

## The decision this supports

> *Which machines should a technician inspect **this shift**, before they fail?*

## Results on held-out data (2,000 cycles, never used for any modelling decision)

| | Reactive maintenance (today) | With the model |
|---|---:|---:|
| Failures caught in advance | 0 of 68 | **61 of 68 (89.7 %)** |
| Unnecessary inspections | 0 | 57 |
| Alerts per 1,000 cycles | 0 | 59 |
| Share of alerts that are real failures | n/a | 52 % |
| **Total cost (illustrative assumptions)** | **$680k** | **$190k (−72 %)** |

Ranking quality: **PR-AUC 0.905** and ROC-AUC 0.981, against a no-skill PR-AUC of 0.034.

## What drives the result

1. **Domain-informed features beat algorithm choice.** Encoding the physics of failure (thermal gap, mechanical
   power, overstrain relative to product type) raised PR-AUC by about +0.11. Hyperparameter tuning added only
   about +0.01.
2. **Probabilities are calibrated.** A predicted 7 % risk corresponds to an observed ~7 % failure rate, so risk
   scores can feed capacity planning directly.
3. **The alert threshold comes from money, not a default.** With a missed failure costing about 20× a false
   alarm, decision theory sets the alert threshold at about 6 %. The value found empirically on training data
   (0.06) matches it.

## Cost assumptions and sensitivity

| Cost of a missed failure | Alert threshold | Recall | Precision |
|---:|---:|---:|---:|
| $2,000 | 0.35 | 83.8 % | 100 % |
| $5,000 | 0.21 | 83.8 % | 98.3 % |
| **$10,000 (base case)** | **0.06** | **89.7 %** | **51.7 %** |
| $20,000 | 0.02 | 95.6 % | 33.5 % |

The model beats reactive maintenance at every threshold tested. Finance needs to confirm the cost of a missed
failure: that figure sets how aggressive the alerting should be.

## Known limits (stated up front)

* **Random failures (RNF)** are unpredictable by design, and no sensor model can catch them.
* **Tool-wear failures (TWF)** are caught only 4 of 10 times. They are rare (46 cases in total) and happen in a
  narrow wear window. A time-series tool-life model is the next step for this failure mode.
* AI4I is a **synthetic dataset built from physical rules**. Expect lower performance on real plant data. Re-train
  and re-calibrate on local history before go-live.

## Recommendation and next 90 days

| Phase | Action | Success metric |
|---|---|---|
| Weeks 1–4 | Shadow mode on 1 line: score live, do not act | PR-AUC ≥ 0.70 on plant data |
| Weeks 5–8 | Pilot alerts to one shift team | ≥ 60 % of failures flagged, < 10 alerts/shift |
| Weeks 9–12 | Cost review with Finance, then roll out | measured downtime-hours avoided |

Monitoring: weekly PR-AUC on newly labelled cycles, input drift (PSI) on torque, speed and tool wear, and a
re-calibration trigger if the Brier score worsens by more than 25 %.
