# Adoption Roadmap: From Study to a Telematics Tariff at an Indonesian Insurer

**Annisa Utama Berliana** · December 2026 ·
[README](../README.md) · [Technical report](technical_report.pdf) · [Model card](../reports/model_card.md)

This note answers the questions an insurer asks before adopting the study: **what is ready, what is missing, how long
it takes and what each step needs from the insurer.** Durations are planning estimates for a mid-sized general
insurer, not measured results.

## 1. In short

| Question | Answer |
|---|---|
| What can be used now? | The pricing pipeline, the validation framework and the tariff export, all tested on 678,013 real policies |
| What is missing? | Indonesian claims and Indonesian driving data. Every limitation below comes from that |
| First business value | **About 4 months**, from the insurer's own data and **without telematics** (phases 0-1) |
| A filed telematics tariff | **17-23 months**, depending on a 6- or 12-month pilot |
| Decision points | Three go / no-go gates; the insurer can stop after phase 1 and still keep its value |

<p align="center"><img src="../reports/figures/17_adoption_roadmap.png" width="95%"></p>

## 2. What is ready and what the insurer adds

| Component | Status | What the insurer adds |
|---|---|---|
| Poisson / gamma GLM tariff with exposure offset, rating factor table with 95 % intervals | Ready, tested | Its own policy and claims data |
| LightGBM challenger, cluster bootstrap, double lift, decile and one-way A/E | Ready, tested | Nothing |
| 13-point validation checklist (CAS Monograph 5 structure) | Ready | Sign-off by its appointed actuary |
| Dislocation, off-balance and capping analysis | Ready | Its renewal rules |
| OJK band, cross-subsidy and adverse-selection analysis in Rupiah | Ready, example band | Its real bands by vehicle category and *wilayah* |
| Sensor data to rating variables, credibility of a driver's score | Ready for car OBD / smartphone at 1 Hz | Vendor data feed; **motorcycle** thresholds |
| Tariff card (JSON) and Streamlit quote explanation | Ready | Integration into its rating engine |
| Benchmark on real claims (freMTPL2) | Done | Not needed |
| Regional benchmarks: real motorcycle claims (Sweden) and Singapore | Done ([notebook 11](../notebooks/11_closer_to_indonesia.ipynb)) | Not needed |

## 3. Limitations and how the roadmap resolves them

A study is only as useful as its limits are clear. Each limit below has an owner phase.

| Limitation | Why it matters | Resolved in |
|---|---|---|
| Claims are **synthetic and Canadian** (So, Boucher & Valdez, 2021) | Relative effects transfer more safely than levels; Indonesian claim costs and traffic differ | Phase 1 (own claims), phase 4 (refit) |
| **No motorcycles** in the telematics data | Motorcycles are most Indonesian vehicles; car thresholds do not apply. Real Swedish motorcycle claims show location and vehicle age matter, the bonus class does not | Phase 2 (thresholds), phase 3 (pilot data) |
| Telematics and claims from the **same period** | A production tariff can only use past driving | Phase 3: score months 1-6, claims after |
| Event rates depend on **traffic and device** (Quito: 26-36 vs 3.7 harsh brakes per 1,000 km) | Relativities from one market mis-price another | Phase 2: calibrate on local trips |
| **OJK band** is one published example | Real bands differ by category and *wilayah* | Phase 0: load the insurer's bands |
| Coaching and switching effects are **scenarios** | Not causal estimates | Phase 3: randomised coaching with a control group |
| A pilot is **small** | Few claims, so relativities are not fully credible | Phase 4: credibility-weighted refit (table below) |
| **Consent and data protection** (UU No. 27/2022) | Driving data is personal data | Phase 0: data protection impact assessment; phase 2: consent flow |

**How credible is a pilot?** Under limited-fluctuation credibility, full credibility for a frequency (error within
±5 % with probability 90 %) needs about **1,082 claims**. A pilot does not reach that, so local relativities are
blended with the study's relativities as the prior: $\hat\beta = Z \hat\beta_{local} + (1 - Z)\hat\beta_{study}$.

| Pilot size (one year) | Claim frequency 5 % | Claim frequency 10 % |
|---|---:|---:|
| 2,000 policies | 100 claims, Z = 0.30 | 200 claims, Z = 0.43 |
| 5,000 policies | 250 claims, Z = 0.48 | 500 claims, Z = 0.68 |
| 10,000 policies | 500 claims, Z = 0.68 | 1,000 claims, Z = 0.96 |

Source: [`reports/metrics/pilot_credibility.csv`](../reports/metrics/pilot_credibility.csv). A 5,000-policy pilot already puts about
half of the weight on local data after one year.

## 4. Phases

### Phase 0 · Discovery and data audit · 4-6 weeks
- **Insurer provides:** 3-5 years of motor policies (exposure, vehicle category, *wilayah*, sum insured, deductible,
  channel) and claims (date, count, amount, cover); current tariff and OJK bands.
- **Work:** load the insurer's real OJK bands and public market data (BPS vehicles and accidents by province,
  OJK insurance statistics); data quality report (the study's checks: exposure, claims without amount, outliers, duplicate profiles),
  data protection impact assessment, scope.
- **Gate:** is the data sufficient for a GLM by vehicle category?

### Phase 1 · Pricing diagnostic on the insurer's own data · 8-10 weeks
- **Work:** rebuild the current tariff as a Poisson / gamma GLM, LightGBM challenger, the 13-point checklist,
  cross-subsidy by quintile within the bands, renewal review list for the riskiest decile.
- **Value without telematics:** pricing inside the band, underwriting actions, a measured view of cross-subsidy.
- **Gate:** is the business case for a pilot positive?

### Phase 2 · Pilot set-up · 2-3 months
- **Work:** choose smartphone SDK or OBD / dongle vendor; consent flow and privacy notice; calibrate harsh-event
  thresholds on local trips for cars **and motorcycles**; randomisation of coaching; data pipeline into the study's
  `sensor` module.
- **Gate:** data quality from the device and enrolment rate.

### Phase 3 · Telematics pilot · 6-12 months
- **Scope:** 2,000-10,000 consenting policies in one or two *wilayah*; coaching for a random half of the riskiest
  fifth, the other half as a control group.
- **Measures:** enrolment and retention, event rates by vehicle type, claim frequency by score band, coaching effect
  against control.
- **Gate (interim read at 6 months):** do scores rank claims on local data?

### Phase 4 · Refit, sign-off and OJK product process · 3-4 months
- **Work:** refit the champion GLM with banded telematics factors on local claims, credibility-weighted with the
  study's relativities (or a Bayesian GLM with the study as prior, as Gunawan, Faizal & Susyanto (2024) did to adapt
  an Indonesian insurer's pricing model to a new distribution channel); dislocation and capping plan; validation checklist; appointed-actuary sign-off; product
  documentation for OJK (POJK 23/2023 on insurance products and marketing channels).

### Phase 5 · Launch and monitoring · ongoing
- Quarterly one-way A/E and calibration by decile, drift of event rates, annual refit, fairness review.

## 5. Team

| Role | Phases | Indicative load |
|---|---|---|
| Pricing actuary (lead, sign-off) | 0-5 | 0.5-1 FTE |
| Data scientist (pipeline owner) | 0-5 | 1 FTE |
| Data engineer (policy, claims and telematics feeds) | 0-3 | 0.5 FTE |
| Product and IT (app, rating engine) | 2-5 | 0.5 FTE |
| Compliance and legal (UU PDP, OJK) | 0, 2, 4 | as needed |
| Telematics vendor | 2-5 | contract |

## 6. Methods from the literature

Two are already applied in [notebook 10](../notebooks/10_methods_from_the_literature.ipynb) and are rerun on the
insurer's data; the others are candidates for the phase 4 challenger.

| Method | Source | Where it enters |
|---|---|---|
| Discrimination-free pricing: remove the indirect effect of a protected attribute (**applied**: champion within 0.7 % for 95 % of policies) | Lindholm, Richman, Tsanakas & Wüthrich (2022) | Phase 4 fairness review |
| Combined actuarial neural network (GLM plus a neural correction) | Schelldorfer & Wüthrich (2019); Richman (2021) | Phase 4 challenger |
| LocalGLMnet: a neural network that keeps GLM-like interpretable coefficients | Richman & Wüthrich (2023) | Phase 4 challenger |
| Consistent scoring and calibration decomposition (**applied**: discrimination ×4.3, miscalibration unchanged) | Fissler, Lorentzen & Mayer (2023) | Phase 1 and 5 validation |
| Lasso (L1) Poisson and gamma GLMs to select a short list of rating factors, new in scikit-learn 1.10 | Plotly (2026), *What's new in scikit-learn 1.10* | Phase 1 factor selection |
| Telematics-boosted Poisson models | Gao, Wang & Wüthrich (2021) | Phase 4 challenger |
| Near-miss events as rating variables | Guillen, Nielsen & Pérez-Marín (2021) | Phase 2 thresholds |

## References

- Fissler, T., Lorentzen, C., & Mayer, M. (2023). Model comparison and calibration assessment: user guide for consistent scoring functions in machine learning and actuarial practice. arXiv:2202.12780.
- Gao, G., Wang, H., & Wüthrich, M. V. (2021). Boosting Poisson regression models with telematics car driving data. *Machine Learning*.
- Goldburd, M., Khare, A., Tevet, D., & Guller, D. (2020). *Generalized Linear Models for Insurance Rating* (CAS Monograph 5, 2nd ed.).
- Gunawan, Faizal, & Susyanto (2024). Adapting the insurance pricing model for distribution channel expansion using the Bayesian GLM. *Operations Research and Decisions*, 34(4).
- Guillen, M., Nielsen, J. P., & Pérez-Marín, A. M. (2021). Near-miss telematics in motor insurance. *Journal of Risk and Insurance*, 88(3), 569-589.
- Lindholm, M., Richman, R., Tsanakas, A., & Wüthrich, M. V. (2022). Discrimination-free insurance pricing. *ASTIN Bulletin*, 52(1), 55-89.
- Plotly (2026). What's new in scikit-learn 1.10: categorical random forests, lasso GLMs, and more. plotly.com/blog/scikit-learn-1-10.
- Richman, R. (2021). AI in actuarial science: a review of recent advances. *Annals of Actuarial Science*, 15(2), 207-258.
- Richman, R., & Wüthrich, M. V. (2023). LocalGLMnet: interpretable deep learning for tabular data. *Scandinavian Actuarial Journal*, 2023(1), 71-95.
- Schelldorfer, J., & Wüthrich, M. V. (2019). Nesting classical actuarial models into neural networks. SSRN 3320525.
- So, B., Boucher, J.-P., & Valdez, E. A. (2021). Synthetic dataset generation of driver telematics. *Risks*, 9(4), 58.
- Undang-Undang Republik Indonesia No. 27 Tahun 2022 tentang Pelindungan Data Pribadi.
