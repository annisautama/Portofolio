# Executive Summary: Telematics for Motor Insurance Pricing and Risk

**Audience:** CEO / Head of Motor, Chief Actuary, Head of Underwriting, Head of Claims, Chief Data Officer
**Decision requested:** approve a **6-12 month smartphone telematics pilot**. Keep prices inside the OJK band and take
the value from risk selection, loss prevention and underwriting.

---

## 1. The question

Do telematics data (how much, when and how people drive) predict **insurance claims** better than the rating factors
insurers already use? And what is that worth for an Indonesian motor insurer whose prices are bound by OJK tariff bands?

## 2. The answer, in one line

**Telematics doubles the ability to rank claim risk** (Gini 0.27 → 0.56 with the same GLM). Under OJK bands, most of that value
comes from **who you insure and how they drive, not from the price**.

## 3. What we built

| Component | Description |
|---|---|
| Data | 100,000 policies with claims (So, Boucher & Valdez, 2021), 10 traditional and 39 telematics variables |
| Evaluation | 5-fold cross-validation grouped by feature-space cluster, because the data was generated with SMOTE |
| Models | Poisson GLMs (actuarial standard), LightGBM Poisson / gamma, boosted GLM; replicating 3 published studies |
| Tariff card | Transparent GLM with near-miss factors, usable by actuaries and readable by a regulator |
| Indonesia layer | OJK band pricing, cross-subsidy, adverse selection and Rupiah impact |
| Delivery | Python package, 6 notebooks, Streamlit tariff card (Rupiah, km), 23 tests |

## 4. Key results

| Metric | Result | What it means |
|---|---:|---|
| Gini, traditional factors → + telematics (same GLM) | **0.27 → 0.56** | Telematics doubles risk ranking |
| Gini, final LightGBM | **0.58** | ML adds a small, significant extra (+0.025) |
| Riskiest / safest decile claim frequency | **×53** | Very wide spread of risk inside one tariff cell |
| Doubling harsh braking | **×1.34** claims | A behaviour customers can change |
| Gender | **not needed** | Fairer tariff at no cost |
| Riskiest 20 % under a flat tariff | **124 %** claims ratio | They are subsidised by the safest 20 % (5 %) |
| Competitor uses telematics, 50 % of safe drivers switch | our claims ratio **40 % → 49 %** | Not using the data becomes a cost |
| Coaching: harsh events −20 % in the riskiest 20 % | **Rp 20 billion** per Rp 1 T premium | Loss prevention, not repricing |

## 5. What makes these numbers trustworthy

1. **The evaluation trap was found and fixed.** Because the data was generated with SMOTE, a random split puts each
   claimant's synthetic "sibling" in training. Gradient boosting looked 0.13 Gini better than the GLM under a random
   split and only 0.03 better under the cluster-grouped split.
2. **Actuarial metrics,** not accuracy: Poisson deviance, Gini / Lorenz, decile calibration, double lift, and cluster-bootstrap confidence intervals.
3. **Published findings replicated:** gender becomes unnecessary (Verbelen et al., 2018), near-miss events price risk
   (Guillen et al., 2021), and classical + telematics is the strongest combination (Gao et al., 2021).

## 6. Risks and governance

| Risk | Mitigation |
|---|---|
| Synthetic, Canadian data | Use relative effects only; re-fit on the pilot's local claims |
| Personal data (UU PDP No. 27/2022) | Explicit opt-in consent, purpose limitation, data minimisation, right to withdraw |
| OJK tariff bands | Price only inside the band; reward safe drivers through non-price benefits |
| Coaching and switching effects are scenarios | Randomised pilot with a control group |

## 7. Recommendation and roadmap

| Phase | Scope | Exit criterion |
|---|---|---|
| **1. Preparation (months 0-2)** | Smartphone telematics app, consent flow, 2,000-5,000 volunteer policies | Enrolment and data quality |
| **2. Pilot (months 3-12)** | Driving scores, randomised coaching for the riskiest group | Measured claim / event reduction vs control |
| **3. Tariff & product (12+)** | Re-fit the GLM tariff card on local claims, pricing inside the band, rewards outside it | Actuarial and compliance sign-off |

---

## Appendix: Part 1, second-by-second driving risk (POLIDriving)

### 1. The question

Can second-by-second driving data (vehicle, driver, weather and road context) tell us **which trips and drivers are
riskier**, reliably enough to support Usage-Based Insurance (UBI) decisions?

### 2. The answer, in one line

**Yes for ranking and tiering, not yet for pricing.** On trips the model had never seen, it ordered all four trips
correctly by risk (Spearman 1.00) and separated elevated-risk driving from normal driving with ROC-AUC 0.925.
It cannot yet assign the exact "Very High" class to a new driver, because almost all Very High examples come from
one synthetic driver.

### 3. What we built

| Component | Description |
|---|---|
| Data | POLIDriving public dataset: 33,319 labeled seconds (≈ 9.3 h) from 4 trips, plus 3 unlabeled trips |
| Model | Class-balanced, tuned CatBoost scoring every second into Low / Medium / High / Very High |
| Trip score | 0–100 UBI risk score (expected risk level), mapped to 4 tiers: Preferred, Standard, Watch, Intervention |
| Decision rule | Cost-aware option that treats missing risk as 3× worse than over-flagging |
| Explanation | SHAP drivers per trip ("why is this trip risky?") |
| Delivery | Python package, Streamlit risk card, Docker, 13 automated tests, CI |

### 4. Key results (every trip scored by a model that never saw it)

| Metric | Result | What it means |
|---|---:|---|
| Trip risk ranking | **4 / 4 correct** | Usable to prioritise coaching and reviews |
| Elevated-risk ROC-AUC | **0.925** | Strong separation of risky vs normal seconds |
| Tier agreement with labels | 3 / 4 trips | Scores are compressed toward the middle |
| Macro F1 (4 classes) | 0.479 | Exact class assignment remains hard |
| Very High recall | ≈ 0 | The Very High class does not transfer across drivers |
| Under-estimated elevated risk | 79 % → **54 %** | With the cost-aware rule (more alerts: 4 % → 12.5 % of seconds) |

### 5. What makes these numbers trustworthy

1. **Honest evaluation.** A random split reports macro F1 **0.97**; on unseen trips the same kind of model scores
   **0.43**. Neighbouring seconds are near-duplicates, so we evaluate **leave-one-trip-out** throughout.
2. **Data audit before modelling.** One published trip is an exact copy of another and was quarantined. The Very High
   class was found to be 97 % synthetic, and labels are mostly semi-supervised propagations of 1,980 expert-checked seconds.
3. **Probability-first selection.** Models were chosen by log-loss, not accuracy. The decision tree had the best
   baseline macro F1 but the worst probabilities.
4. **Calibration tested, then rejected.** Fitting calibration on 3 trips made unseen-trip performance worse
   (log-loss 0.52 → 0.81), so the model ships uncalibrated and is used only for ranking.

### 6. Risks and governance

| Risk | Mitigation |
|---|---|
| Only 3 real drivers + 1 synthetic | Pilot only; re-validate on 30+ drivers before scale-up |
| Labels are proxies, not claims | Link telematics to claims / incidents in the pilot |
| **Heart rate** is the top predictor (health data) | Use only with explicit consent, for real-time safety alerts, never for price |
| Weather and road context drive predictions | Fairness review; behaviour-only model for any pricing use |
| Scores compress extremes | Use tiers and rankings, not absolute scores, for actions |

### 7. Recommendation and roadmap

| Phase | Scope | Exit criterion |
|---|---|---|
| **1. Pilot (now)** | Tier trips, send coaching nudges to Watch / Intervention drivers | Coaching engagement; no pricing impact |
| **2. Data** | 30+ consenting drivers, linked to claims or incidents | Leave-one-driver-out AUC ≥ 0.85 on outcome labels |
| **3. Calibrate** | Fit calibration on held-out drivers | Calibration error within tolerance across drivers |
| **4. Pricing study** | Behaviour-only model, fairness review, regulator engagement | Sign-off by underwriting, legal and compliance |


---

*Details:* [Ringkasan Eksekutif (Bahasa Indonesia)](ringkasan_eksekutif.md) · [README](../README.md) · [Model Card](model_card.md) ·
[Slides](executive_summary_deck.pdf) · [Part 2 metrics](pricing_metrics.json) · [Part 1 metrics](final_metrics.json)
