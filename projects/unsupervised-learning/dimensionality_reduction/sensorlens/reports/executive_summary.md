# Executive Summary: SensorLens

**Audience:** product and engineering leads for an electronic-nose (gas sensing) device; field operations
**Decision requested:** ship the full-feature gas classifier with a label-free drift monitor and a short
"top-up" recalibration protocol. Do **not** ship a compressed (8-D) model to save resources, and do not rely on model
confidence to detect failure.

---

## 1. The question

An electronic nose with 16 low-cost metal-oxide sensors produces 128 correlated features per measurement. It is
calibrated once and used for years. Two questions decide how it is built and maintained:

1. Can the 128 features be compressed into a small representation without losing the ability to identify gases?
2. Can that representation tell us **when the sensors have drifted** and the device needs recalibration?

Data: 13,910 measurements of 6 gases over 36 months (UCI Gas Sensor Array Drift dataset). Every model is trained on
months 1-10 (the calibration period) and judged on months 11-36, the way a deployed device would be.

## 2. The answer, in one line each

- **Compression works on day one.** 8 of 128 dimensions keep gas identification at macro F1 0.98 (vs 0.99).
- **Drift, not dimension, is the problem.** Months later every model, compressed or not, falls to about 0.58; the
  worst period reaches 0.32. Standard random cross-validation reports 0.99 and would have hidden this.
- **A small labelled top-up fixes it.** Keeping the calibration data and adding 10 labelled samples per gas from the
  new period lifts F1 to 0.94. Compressed models only reach 0.33-0.77 with the same labels.
- **Drift can be detected without labels.** A PCA reconstruction monitor tracks the real accuracy; the classifier's
  own confidence does not.

## 3. Evidence

| Finding | Number |
|---|---|
| Same model, random cross-validation vs later months | macro F1 **0.99 vs 0.58** (worst period 0.32) |
| Variance held by 7 / 18 principal components | 95 % / 99 % |
| Largest component | **concentration** (57 % of variance, rho 0.76 with log ppmv), not gas identity |
| 8-D PCA vs 128 features, calibration period | macro F1 0.983 vs 0.991 |
| Best unsupervised gas clusters | autoencoder latent, ARI 0.57 (PCA 0.29), within the calibration period only |
| Autoencoder reconstruction error on later months | 2.5x PCA's: a nonlinear fit to calibration data extrapolates worst |
| Gas centroids after drift | 0.7-1.3 within-gas spreads from calibration, in different directions per gas |
| Monitor (PCA reconstruction ratio) vs real F1, 45 period pairs | Spearman **-0.56**; ROC AUC 0.76 for F1 < 0.80 |
| Classifier confidence vs real F1 | Spearman -0.19 (not significant); AUC 0.48 (chance) |

## 4. What restores accuracy after drift

| Option | Labels needed per period | Macro F1, months 11-36 | Worst period |
|---|---:|---:|---:|
| Do nothing | 0 | 0.58 | 0.32 |
| Re-standardise each period (no labels) | 0 | 0.62 | 0.39 |
| Relabel the whole previous period and retrain | hundreds to thousands | 0.74 | 0.30 |
| **Top-up: calibration data + 10 samples per gas** | **~56** | **0.94** | **0.85** |
| Top-up: 20 samples per gas | ~110 | 0.96 | 0.89 |
| Same top-up (10/gas) on an 8-D PCA model | ~56 | 0.77 | 0.57 |

## 5. Recommendation

| Component | Specification | Why |
|---|---|---|
| **Classifier** | Logistic regression on all 128 features (signed-log scaling) | Same day-one accuracy as any compressed model; recovers best after recalibration; tiny to run |
| **Drift monitor** | PCA (95 % variance) fitted on calibration data; alarm when reconstruction ratio ≥ 3 | Needs no labels; caught 92 % of drops below F1 0.80 |
| **Recalibration protocol** | On alarm: present each reference gas ~10 times, refit on calibration data + new samples | 0.58 → 0.94 for ~56 labelled measurements |
| **Hardware option** | Pilot a 4-sensor array (s02, s04, s10, s14) | 0.91 vs 0.94 after recalibration; more drift-robust without it (0.66 vs 0.59) |

## 6. Risks and limits

| Risk | Mitigation |
|---|---|
| Laboratory data: one array, controlled conditions, pure gases | Field pilot with humidity / temperature logging before rollout |
| Almost every period pair degrades (84 %), so the alarm mostly says *when*, not *whether* | Combine the alarm with a maximum calibration interval |
| The 4-sensor subset was chosen and tested on the same array | Prospective test on new hardware before a design change |
| Top-up assumes reference gases can be presented on demand | Cost the field calibration kit as part of the decision |
| Batches are the only time stamp | Log timestamps in the field to monitor within-period drift |

## 7. Next steps

| Phase | Scope | Exit criterion |
|---|---|---|
| **1. Ship (month 1)** | Full-feature classifier + monitor + recalibration SOP | Monitor running on every device; SOP tested by field team |
| **2. Pilot (months 2-4)** | Field data with timestamps; 4-sensor prototype in parallel | Alarm precision / recall confirmed on field data |
| **3. Improve (quarter 2)** | Drift-invariant representations (domain-adversarial / contrastive), active label selection | Fewer labels per recalibration at equal F1 |

---

*Details:* [README](../README.md) · [Model card](model_card.md) · [Slides](executive_summary_deck.pdf) ·
[Final metrics](final_metrics.json) · [Notebooks](../notebooks/)
