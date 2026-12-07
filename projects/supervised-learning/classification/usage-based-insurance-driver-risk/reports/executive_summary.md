# Executive Summary: Telematics Driver Risk for Usage-Based Insurance

**Audience:** Head of Underwriting, Head of Claims / Safety, Chief Data Officer
**Decision requested:** approve a pilot for **trip risk tiering and safety coaching**. Do not use the model for premium pricing yet.

---

## 1. The question

Can second-by-second driving data (vehicle, driver, weather and road context) tell us **which trips and drivers are
riskier**, reliably enough to support Usage-Based Insurance (UBI) decisions?

## 2. The answer, in one line

**Yes for ranking and tiering, not yet for pricing.** On trips the model had never seen, it ordered all four trips
correctly by risk (Spearman 1.00) and separated elevated-risk driving from normal driving with ROC-AUC 0.925.
It cannot yet assign the exact "Very High" class to a new driver, because almost all Very High examples come from
one synthetic driver.

## 3. What we built

| Component | Description |
|---|---|
| Data | POLIDriving public dataset: 33,319 labeled seconds (≈ 9.3 h) from 4 trips, plus 3 unlabeled trips |
| Model | Class-balanced, tuned CatBoost scoring every second into Low / Medium / High / Very High |
| Trip score | 0–100 UBI risk score (expected risk level), mapped to 4 tiers: Preferred, Standard, Watch, Intervention |
| Decision rule | Cost-aware option that treats missing risk as 3× worse than over-flagging |
| Explanation | SHAP drivers per trip ("why is this trip risky?") |
| Delivery | Python package, Streamlit risk card, Docker, 13 automated tests, CI |

## 4. Key results (every trip scored by a model that never saw it)

| Metric | Result | What it means |
|---|---:|---|
| Trip risk ranking | **4 / 4 correct** | Usable to prioritise coaching and reviews |
| Elevated-risk ROC-AUC | **0.925** | Strong separation of risky vs normal seconds |
| Tier agreement with labels | 3 / 4 trips | Scores are compressed toward the middle |
| Macro F1 (4 classes) | 0.479 | Exact class assignment remains hard |
| Very High recall | ≈ 0 | The Very High class does not transfer across drivers |
| Under-estimated elevated risk | 79 % → **54 %** | With the cost-aware rule (more alerts: 4 % → 12.5 % of seconds) |

## 5. What makes these numbers trustworthy

1. **Honest evaluation.** A random split reports macro F1 **0.97**; on unseen trips the same kind of model scores
   **0.43**. Neighbouring seconds are near-duplicates, so we evaluate **leave-one-trip-out** throughout.
2. **Data audit before modelling.** One published trip is an exact copy of another and was quarantined. The Very High
   class was found to be 97 % synthetic, and labels are mostly semi-supervised propagations of 1,980 expert-checked seconds.
3. **Probability-first selection.** Models were chosen by log-loss, not accuracy. The decision tree had the best
   baseline macro F1 but the worst probabilities.
4. **Calibration tested, then rejected.** Fitting calibration on 3 trips made unseen-trip performance worse
   (log-loss 0.52 → 0.81), so the model ships uncalibrated and is used only for ranking.

## 6. Risks and governance

| Risk | Mitigation |
|---|---|
| Only 3 real drivers + 1 synthetic | Pilot only; re-validate on 30+ drivers before scale-up |
| Labels are proxies, not claims | Link telematics to claims / incidents in the pilot |
| **Heart rate** is the top predictor (health data) | Use only with explicit consent, for real-time safety alerts, never for price |
| Weather and road context drive predictions | Fairness review; behaviour-only model for any pricing use |
| Scores compress extremes | Use tiers and rankings, not absolute scores, for actions |

## 7. Recommendation and roadmap

| Phase | Scope | Exit criterion |
|---|---|---|
| **1. Pilot (now)** | Tier trips, send coaching nudges to Watch / Intervention drivers | Coaching engagement; no pricing impact |
| **2. Data** | 30+ consenting drivers, linked to claims or incidents | Leave-one-driver-out AUC ≥ 0.85 on outcome labels |
| **3. Calibrate** | Fit calibration on held-out drivers | Calibration error within tolerance across drivers |
| **4. Pricing study** | Behaviour-only model, fairness review, regulator engagement | Sign-off by underwriting, legal and compliance |

---

*Details:* [README](../README.md) · [Model Card](model_card.md) · [Slides](executive_summary_deck.pdf) ·
[Final metrics](final_metrics.json)
