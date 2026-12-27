# Executive Summary: Telematics Motor Insurance Pricing for Indonesia

**Audience:** Head of Motor, Chief Actuary / Head of Pricing, Head of Underwriting, Chief Data Officer
**Decision requested:** approve a **6-12 month smartphone telematics pilot**. Keep prices inside the OJK band; take the
value from risk selection, loss prevention and underwriting.

---

## 1. The problem

Indonesian motor tariffs use a few factors (vehicle category, sum insured, *wilayah*) inside OJK bands. None describes
how the car is driven. As a result, **safe drivers subsidise risky ones**, an insurer cannot **reduce** claims, and once
a competitor uses telematics the safe customers leave (**adverse selection**).

## 2. The answer, in one line

**Driving data doubles the ability to rank claim risk** (Gini 0.27 → 0.56 with the same GLM), a transparent GLM tariff
captures almost all of it, and under OJK bands the value comes from **who you insure and how they drive, not the price**.

## 3. What was built

| Component | Description |
|---|---|
| Data | 100,000 policies with claims (So, Boucher & Valdez, *Risks* 2021); raw 1 Hz trips from Quito (POLIDriving) |
| Sensor to rating variables | Harsh-event detection with the tariff's definition; credibility of a driver's score |
| Champion tariff | Poisson GLM, no gender, no credit score; exported as a tariff card |
| Challenger | LightGBM Poisson on the same information, used to find what the GLM misses |
| Implementation pack | Rating factor table, one-way A/E, dislocation and off-balance |
| Indonesia business case | OJK band pricing, cross-subsidy, adverse selection, coaching, pilot plan |
| External benchmark | Same pipeline on 678,013 real French motor policies (freMTPL2): calibrated GLM, stable validation |
| Closer to Indonesia | Real motorcycle claims (Sweden) and a Southeast Asian portfolio (Singapore): location ×4.3 for motorcycle theft cover, NCD ×0.50 |
| Delivery | Python package, 9 notebooks, Streamlit tariff card in Rupiah, 23 tests, CI, Docker |

## 4. Key results

| Metric | Result | What it means |
|---|---:|---|
| Gini, traditional factors → + telematics (same GLM) | **0.27 → 0.56** | Telematics doubles risk ranking |
| Champion without gender and credit score | **0.55** | Fit for Indonesia at almost no cost |
| Challenger (machine learning) | 0.57 | Small extra; keep the transparent GLM |
| Riskiest / safest decile claim frequency | **×60** | Very wide risk spread inside one tariff cell |
| Doubling harsh braking | **×1.35** claims | A behaviour customers can change |
| Riskiest 20 % under a flat tariff | **114 %** claims ratio | Subsidised by the safest 20 % (4 %) |
| Competitor uses telematics, 50 % of safe drivers switch | our claims ratio **40 % → 48 %** | Not using the data becomes a cost |
| Coaching: harsh events −20 % in the riskiest 20 % | **≈ Rp 23 billion** per Rp 1 T premium | Loss prevention, not repricing |
| Moving to a telematics tariff | 93 % of premiums change by > 10 % | Phase in over several renewals |

## 5. What makes these numbers trustworthy

1. **An evaluation trap was found and fixed.** The data was generated with SMOTE, so a random split flatters flexible
   models (challenger vs champion Gini 0.66 vs 0.53). With cluster-grouped cross-validation the gap is 0.55 vs 0.52.
2. **Actuarial validation,** not accuracy: Poisson deviance, Gini / Lorenz, decile calibration, double lift, one-way A/E,
   cluster-bootstrap confidence intervals.
3. **Published findings replicated:** gender becomes unnecessary (Verbelen et al., 2018), near-miss events price risk
   (Guillen et al., 2021), classical + telematics is the strongest combination (Gao, Wang & Wüthrich, 2021).
4. **Tested on real claims:** the same pipeline on 678,013 real French motor policies (freMTPL2, the standard public
   benchmark) gives a calibrated GLM (observed / expected 0.92-1.04 per decile) and confirms that the random-split gap
   above is an artefact of synthetic data.
5. **Weaknesses stated:** the one-way review shows the mileage and braking effects need banding in the next version.

## 6. Risks and governance

| Risk | Mitigation |
|---|---|
| Synthetic, Canadian claims | Use relative effects only; refit on the pilot's local claims |
| Event rates depend on traffic and device (Quito: 26-36 vs 3.7 harsh brakes per 1,000 km) | Calibrate thresholds on local traffic before scoring |
| A driver's score needs ~15,000 km to be credible | Score after 3-6 months; blend with the portfolio rate |
| Personal data (UU PDP No. 27/2022) | Explicit opt-in consent, purpose limitation, data minimisation, right to withdraw |
| OJK tariff bands | Price only inside the band; reward safe drivers outside the price |
| Coaching and switching effects are scenarios | Randomised pilot with a control group |

## 7. Recommendation and roadmap

| Phase | Scope | Exit criterion |
|---|---|---|
| **1. Preparation (months 0-2)** | Smartphone telematics app, consent flow, 2,000-5,000 volunteer policies in one *wilayah* | Enrolment and data quality |
| **2. Pilot (months 3-12)** | Local event calibration, driving scores, randomised coaching for the riskiest group | Measured event / claim reduction vs control |
| **3. Tariff and product (12+)** | Refit the champion GLM on local claims with banded telematics factors; price inside the band, rewards outside | Actuarial and compliance sign-off |

---

*Details:* [README](../README.md) · [Technical report](../docs/technical_report.md) · [Model card](model_card.md) · [Slides](executive_summary_deck.pdf) ·
[Rating factor table](rating_factor_table.csv) · [Metrics](pricing_metrics.json)
