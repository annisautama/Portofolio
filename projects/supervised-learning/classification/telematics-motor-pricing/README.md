# Telematics Motor Insurance Pricing for Indonesia

### From raw driving data to a tariff a pricing actuary can file, validate and explain

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Poisson_GLM-4051B5?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-Challenger-02569B?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Tariff_Card-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-28_passing-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

📄 [Technical report (PDF)](docs/technical_report.pdf) · [Markdown](docs/technical_report.md) ·
📊 [Slides (PDF)](reports/executive_summary_deck.pdf) · [PowerPoint](reports/executive_summary_deck.pptx) · 📝 [Executive summary](reports/executive_summary.md) ·
✅ [Model card and validation checklist](reports/model_card.md) · 📋 [Rating factor table](reports/rating_factor_table.csv) ·
🗺️ [Adoption roadmap](docs/adoption_roadmap.md)

---

## Summary

Indonesian motor tariffs cannot see how a car is driven. This study measures what driving data adds to a motor
tariff, builds a **Poisson GLM tariff** a pricing actuary can file, and shows where the value lies under OJK tariff
bands.

| Result | Value |
|---|---:|
| Risk ranking (Gini of claim frequency), traditional factors → + telematics, same GLM | **0.27 → 0.56** (+0.29, 95 % CI 0.26 to 0.32) |
| Champion tariff for Indonesia (no gender, no credit score) | **0.55**; dropping both costs only 0.011 |
| Machine-learning challenger on the same information | 0.57 (+0.022 over the champion, CI 0.011 to 0.033) |
| Claim frequency, riskiest 10 % vs safest 10 % of drivers | **×60** |
| Doubling harsh braking / doubling kilometres | **×1.35** / ×1.74 expected claims |
| Calibration of the champion, observed / expected per decile | 0.87 to 1.22 |
| Indonesia: claims ratio of the riskiest 20 % under one flat tariff | **114 %** (safest 20 %: 4 %) |
| Indonesia: insurer without telematics if half the safe drivers switch | claims ratio **40 % → 48 %** |
| Indonesia: coaching scenario (harsh events −20 % in the riskiest fifth) | claims **−5.7 %** ≈ **Rp 23 billion** per Rp 1 trillion of premium |
| Raw sensor data: harsh brakes per 1,000 km, Quito drivers vs portfolio median | **26-36 vs 3.7**: relativities must be recalibrated locally |
| External benchmark on **678,013 real policies** (freMTPL2): same GLM and challenger | Gini 0.29 / 0.35, calibration 0.92-1.04; results stable across split designs |

**Conclusion:** telematics doubles an insurer's ability to rank claim risk, and a transparent GLM captures almost all
of it. Under OJK bands the value comes from **risk selection, loss prevention and underwriting** rather than price.

---

## 1. Business problem

Indonesian motor insurers price inside **OJK tariff bands** (SEOJK 6/SEOJK.05/2017) using a few factors: vehicle
category, sum insured and region (*wilayah*). None of them describes **how the car is driven**.

| Problem | What it costs the insurer |
|---|---|
| **Cross-subsidy** | Safe drivers overpay for risky ones; the riskiest fifth of a book can run a claims ratio above 100 % |
| **Adverse selection** | Telematics products already exist in Indonesia. Once a competitor can recognise safe drivers, they leave, and the insurer without the data keeps the risky ones |
| **No lever on claims** | Without behaviour data, an insurer can only reprice risk, never reduce it |

**Is this a real problem in Indonesia?** Motor is one of the largest general-insurance lines, about **Rp 20 trillion**
of premium in 2024 (AAUI), with a claims ratio of about **40 %** in the first three quarters of 2025. Insurers compete
inside a narrow band, so selecting and keeping good risks matters more than price. Telematics products already exist
(for example MSIG FlexPro U-Drive), and UU No. 27/2022 on Personal Data Protection shapes how driving data may be
collected. What this study cannot show is the **level** of Indonesian risk: the claims data is Canadian and synthetic.

## 2. Users and questions

| User | Question | Answered in |
|---|---|---|
| **Pricing actuary** (primary) | Which rating variables, which relativities, does the tariff validate, what happens at renewal? | Sections 5-7; notebooks 03-07; rating factor table; tariff card |
| Underwriting | Which customers to review at renewal; how a quote is built | Section 8; Streamlit tariff card |
| Product / management | Is a telematics pilot worth it under OJK rules? | Section 8; executive summary and deck |
| Telematics / data team | How do raw signals become rating variables, and how much driving is needed? | Section 4; notebook 02 |

## 3. Data and evaluation design

| Source | Content | Use |
|---|---|---|
| So, Boucher & Valdez (2021), *Risks* 9(4) | 100,000 policies, 86,024 policy-years, 4,494 claims; 10 traditional, 16 usage and 22 near-miss variables | Fitting and validating the tariff |
| POLIDriving (Marcillo et al., 2024) | Real 1 Hz OBD-II trips, four drivers in Quito | Building rating variables from raw data |
| freMTPL2freq (CASdatasets; Noll, Salzmann & Wüthrich, 2018) | **678,013 real** French motor TPL policies, 358,360 policy-years, 36,056 claims; classical factors only | External benchmark of the pipeline on real claims |

Data quality: 408 claims without an amount are kept for frequency only; 140 very-low-mileage policies with extreme
event rates are handled with log transforms. Notebook: [01 · Business problem and data](notebooks/01_business_problem_and_data.ipynb).

**An evaluation trap in synthetic data.** The portfolio was generated with **SMOTE**, which interpolates new records
between real ones, so **72 % of claimants have another claimant as nearest neighbour** (base rate 4 %). A random split
leaks those neighbourhoods into the test set. Every model is therefore evaluated with **5-fold cross-validation grouped
by 1,000 feature-space clusters**, and model differences with a **cluster bootstrap**. The nearest-neighbour
"prediction" drops from AUC 0.84 to 0.63.

<p align="center"><img src="reports/figures/01_smote_neighbourhoods.png" width="80%"></p>

## 4. Methodology

```mermaid
flowchart LR
    A[Raw 1 Hz sensor data<br/>speed, time] -->|event detection| B[Rating variables<br/>km, rush-hour share,<br/>harsh brakes per 1,000 km]
    B --> C[Champion tariff<br/>Poisson GLM, no gender,<br/>no credit score]
    C -->|validated against| D[Challenger<br/>LightGBM Poisson]
    C --> E[Implementation pack<br/>rating table, one-way A/E,<br/>dislocation, off-balance]
    C --> F[Indonesia business case<br/>OJK band, adverse selection,<br/>coaching, pilot plan]
```

| Component | Method |
|---|---|
| Claim frequency | Poisson GLM, log link, log(exposure) offset; relativities with 95 % CIs |
| Claim severity | Gamma GLM, log link, weighted by claim count; pure premium = frequency × severity |
| Challenger | LightGBM, Poisson objective, exposure offset as `init_score`, early stopping, balance property |
| Validation | Poisson deviance, Gini / Lorenz, decile calibration, double lift, one-way A/E, cluster bootstrap |
| Implementation | Rating factor table, off-balance, dislocation with a ±25 % cap solved to stay revenue-neutral |
| Sensor data | Harsh event = speed change ≥ 12.9 km/h in 1 s; Garwood intervals; limited-fluctuation credibility |
| Business case | Risk-based rate inside the OJK band, adverse-selection and coaching scenarios in Rupiah |

All formulas and assumptions are written out in the [technical report](docs/technical_report.md).

### From raw sensor data to rating variables · [notebook 02](notebooks/02_from_sensor_data_to_rating_variables.ipynb)

A tariff never sees raw signals. Real 1 Hz trips from four Quito drivers are turned into the **same rating variables**
the portfolio uses, with the same definition: a harsh brake is a speed drop of at least 8 mph (12.9 km/h) within one
second.

<p align="center"><img src="reports/figures/02_raw_trip_harsh_events.png" width="80%"></p>

* **Event rates are local.** The Quito drivers record **26-36 harsh brakes per 1,000 km** (one driver none) against a
  portfolio median of 3.7, which would put them in the riskiest 2 % of the Canadian book. Dense urban traffic produces
  more events at the same risk, so **relativities cannot be copied from another market**.
* **Credibility takes kilometres.** At a typical rate of 4 harsh brakes per 1,000 km, about **15,000 km** of driving are
  needed to know a driver's rate within ±25 % (61 events). Score new customers after 3-6 months and blend with the
  portfolio rate meanwhile.

<p align="center"><img src="reports/figures/03_sensor_vs_portfolio.png" width="70%"></p>

## 5. Results

### 5.1 The current tariff without telematics · [notebook 03](notebooks/03_current_tariff_without_telematics.ipynb)

A Poisson GLM on all traditional factors reaches a **Gini of 0.27**. LightGBM on the same factors is no better (0.25).
Gender is not significant (likelihood-ratio p = 0.63), as Verbelen, Antonio & Claeskens (2018) found once telematics
is used.

### 5.2 The value of telematics · [notebook 04](notebooks/04_value_of_telematics.ipynb)

| Model (out-of-fold, mean over 5 folds) | Poisson deviance ↓ | Gini ↑ |
|---|---:|---:|
| GLM, traditional factors | 0.3122 | 0.265 |
| LightGBM, traditional factors | 0.3140 | 0.254 |
| LightGBM, + usage (pay-as-you-drive) | 0.2756 | 0.541 |
| LightGBM, + near-miss behaviour (pay-how-you-drive) | 0.2639 | 0.581 |
| GLM, traditional + telematics | 0.2712 | 0.558 |
| **GLM champion: telematics, no gender, no credit score** | **0.2735** | **0.546** |
| LightGBM challenger: same information as the champion | 0.2673 | 0.569 |

<p align="center"><img src="reports/figures/05_gini_by_data_layer.png" width="48%"> <img src="reports/figures/06_lorenz_curves.png" width="40%"></p>

**The data makes the difference, not the algorithm.** Usage (how much and when people drive) brings most of the gain;
near-miss behaviour adds a further significant step.

### 5.3 The champion tariff · [notebook 05](notebooks/05_champion_tariff.ipynb)

The filed tariff is a **Poisson GLM with log(exposure) offset**, following the near-miss pricing of Guillen, Nielsen &
Pérez-Marín (2021). It drops **gender** (not needed) and **credit score** (not available to Indonesian motor insurers),
at a cost of only 0.011 Gini.

| Telematics factor | Effect on expected claims |
|---|---|
| Harsh braking per 1,000 km | doubling → **×1.35** |
| Harsh acceleration per 1,000 km | doubling → ×1.10 |
| Kilometres driven | doubling → ×1.74 (less than proportional, as in Boucher, Côté & Guillen, 2017) |
| Share of days the car is used | 75 % vs 49 % (median) → ×1.21 |

<p align="center"><img src="reports/figures/07_harsh_braking_dose_response.png" width="60%"></p>

The GLM is exported as a **tariff card** (`models/telematics_tariff_card.json`): coefficients plus the portfolio's rate
distribution, evaluable without statsmodels by a rating engine or the app.

## 6. Validation · [notebook 06](notebooks/06_challenger_and_validation.ipynb)

* **Evaluation design matters.** On a random split the challenger looks far ahead (Gini 0.66 vs 0.53); on the
  cluster-grouped split the gap is 0.55 vs 0.52. The GLM is almost unaffected by the SMOTE artefact.
* **Challenger vs champion:** +0.022 Gini (CI 0.011 to 0.033), small next to the +0.29 from telematics data. Decision:
  **file the GLM**, use the challenger to find what the next GLM version should add.
* **Calibration:** observed / expected between 0.87 and 1.22 in every decile.
* **Double lift:** where the champion and the traditional tariff disagree, the champion is right (observed frequency
  0.1× to 2.7× the mean across buckets; the traditional tariff is flat).
* **Severity:** claim cost is much harder to predict than claim count (gamma deviance 1.40 → 1.35). The champion pure
  premium still ranks claim amounts far better than the traditional tariff: **Gini 0.43 → 0.56**.

<p align="center"><img src="reports/figures/08_calibration_deciles.png" width="48%"> <img src="reports/figures/09_double_lift.png" width="48%"></p>

### 6.1 External benchmark on real claims · [notebook 09](notebooks/09_benchmark_on_real_claims.ipynb)

The portfolio above is synthetic, so the non-telematics part of the pipeline was rerun on **freMTPL2freq**, the
standard public benchmark of actuarial learning (678,013 real French motor policies, 36,056 claims).

| Out-of-fold, 5 folds grouped by rating profile | Poisson deviance | Deviance explained | Gini |
|---|---:|---:|---:|
| One rate for everyone | 0.6249 | 0 % | 0 |
| Poisson GLM (champion structure) | 0.5936 | 5.0 % | **0.293** |
| LightGBM challenger | 0.5731 | 8.3 % | **0.350** |

* **The pipeline holds on real data:** the GLM is calibrated (observed / expected 0.92-1.04 in every decile) and
  both models are balanced.
* **The SMOTE trap is confirmed as a data artefact:** on real claims the challenger's lead is the same under a random
  and a grouped split (+0.061 vs +0.057); on the synthetic portfolio it shrank from +0.125 to +0.031.
* **The challenger's message is the same:** +0.057 Gini (CI 0.053 to 0.062) over a GLM without interactions; the next
  GLM version needs better structure for continuous factors, as the one-way A/E in section 7 also shows.
* **Independent cross-check:** Plotly's test of scikit-learn 1.10 on the same data (75/25 split) reports a test
  Poisson deviance of 0.5745 for a random forest and 0.5900 for the best lasso GLM; here LightGBM reaches 0.5731 and
  the GLM 0.5936 out-of-fold.

<p align="center"><img src="reports/figures/16_benchmark_real_claims.png" width="90%"></p>

### 6.2 Two methods from the literature · [notebook 10](notebooks/10_methods_from_the_literature.ipynb)

| Method | Question | Result |
|---|---|---|
| Score decomposition (Fissler, Lorentzen & Mayer, 2023) | Is the new tariff better at ranking, or only better calibrated? | Discrimination **0.012 → 0.051** (×4.3); miscalibration stays at 0.001-0.002 for every model, on synthetic and real claims |
| Discrimination-free pricing (Lindholm, Richman, Tsanakas & Wüthrich, 2022) | Does removing gender hide it in other factors? | No: the champion is within **0.7 %** of the discrimination-free premium for 95 % of policies (at most 2.4 %) |

<p align="center"><img src="reports/figures/18_literature_methods.png" width="90%"></p>

The full **13-point validation checklist** (CAS Monograph 5 structure), with status and evidence for each check, is
in the [model card](reports/model_card.md#validation-checklist): 9 passed (including the external benchmark), 3 passed with an action (one-way fit,
dislocation, regulatory review), 1 not yet met (transfer to the Indonesian market).

## 7. Implementation · [notebook 07](notebooks/07_tariff_implementation.ipynb)

What a pricing actuary needs before filing:

* **Rating factor table** ([CSV](reports/rating_factor_table.csv)): every level relative to the largest one, telematics
  factors banded against the portfolio median, each with a 95 % CI. Example: 16 harsh brakes per 1,000 km → ×1.78.
* **One-way actual vs expected:** exact on categorical factors, but **not flat on the telematics factors** (harsh braking
  A/E 0.86-1.22, km driven 0.79-1.11). The log-linear form is too rigid: the next version should band these variables,
  which is also where the challenger finds its extra Gini.
* **Dislocation and off-balance:** moving from a traditional to a telematics tariff changes 93 % of premiums by more
  than 10 % (55 % down, 38 % up). With a ±25 % cap per renewal, 83 % of customers hit the cap and the rates need a
  ×1.61 rebalancing to stay revenue-neutral, so the tariff should be **phased in over several renewals**.

<p align="center"><img src="reports/figures/11_one_way_actual_vs_expected.png" width="70%"></p>
<p align="center"><img src="reports/figures/12_dislocation.png" width="55%"></p>

## 8. Indonesia business case · [notebook 08](notebooks/08_indonesia_business_case.ipynb)

Losses are rescaled so that a flat mid-band tariff gives the motor line's 40 % claims ratio; OJK band example 3.82-4.20 %
of a Rp 200 million sum insured; only relative risk from the source portfolio is used.

| Quintile of telematics risk | 1 (safest) | 2 | 3 | 4 | 5 (riskiest) |
|---|---:|---:|---:|---:|---:|
| Claims ratio, flat tariff | 4 % | 12 % | 20 % | 34 % | **114 %** |
| Claims ratio, priced inside the OJK band | 4 % | 13 % | 20 % | 33 % | 110 % |

<p align="center"><img src="reports/figures/13_cross_subsidy_quintiles.png" width="48%"> <img src="reports/figures/15_adverse_selection.png" width="48%"></p>

The band moves prices by at most ±3.8 %, so pricing alone barely changes the picture. The value comes from three levers:

| Lever | Result |
|---|---|
| **Risk selection** | If 10 / 25 / 50 % of safe drivers switch to a telematics competitor, the claims ratio of the insurer without data rises 40 % → 41 / 44 / 48 % |
| **Loss prevention** | Harsh events −10 / 20 / 30 % in the riskiest fifth → claims −2.8 / 5.7 / 8.7 % ≈ **Rp 11 / 23 / 35 billion per Rp 1 trillion of premium** (scenario) |
| **Underwriting and product** | Renewal review of the riskiest decile (×60 frequency), deductibles, rewards outside the price, pay-per-km cover |

**Pilot plan:** 6-12 months, 2,000-5,000 smartphone-telematics policies in one *wilayah*, consent under UU PDP, event
thresholds calibrated on local traffic, randomised coaching, then the champion GLM refitted on local claims.

### 8.1 Closer to Indonesia: motorcycles and Southeast Asia · [notebook 11](notebooks/11_closer_to_indonesia.ipynb)

Indonesian claims data is not public: the Indonesian studies on motor claims use confidential company data. Two real
public portfolios fill the two gaps that matter most for Indonesia.

| Portfolio | Size | Key findings |
|---|---|---|
| **Swedish motorcycles**, partial casco: theft, fire (Ohlsson & Johansson, 2010) | 62,436 policies, 693 claims | Big-city centre **×4.3**, owner 16-25 **×5.8**, new bike ×2.4; **bonus class not significant** (p = 0.20); out-of-fold Gini 0.57 (CI 0.53-0.60); LightGBM adds nothing (+0.004, CI −0.007 to 0.012) |
| **Singapore** motor (Frees & Valdez, 2008) | 7,483 policies, 523 claims | **50 % No Claims Discount ×0.50**; driver age adds nothing once NCD is known (p = 0.88); Gini 0.23 |

For an Indonesian insurer: location inside a *wilayah* is a strong factor for motorcycle theft; theft cover does not
respond to driving, so motorcycle telematics should add **location and parking** data, not only harsh events; with
about 700 claims a small GLM is enough, which is what a pilot will have.

<p align="center"><img src="reports/figures/19_regional_benchmarks.png" width="85%"></p>

### Streamlit tariff card

`streamlit run app/app.py` quotes one policy: expected claims, risk percentile, rate inside the OJK band, annual premium
in Rupiah, a coaching what-if, and each factor's multiplier against the portfolio's typical policy. Driving behaviour can
be entered by hand or taken from a POLIDriving driver measured in notebook 02.

## 9. Limitations and adoption roadmap · [roadmap](docs/adoption_roadmap.md)

Every limitation of the study comes from one gap: **no Indonesian claims and no Indonesian driving data.** The
roadmap closes it in phases, and the insurer gets value before any telematics device is installed.

| Limitation | Resolved in |
|---|---|
| Claims are **synthetic** (SMOTE + neural network) and **Canadian**; levels do not transfer | Phase 1 on the insurer's own claims; phase 4 refit |
| **No motorcycles** in the telematics data (partly addressed: real Swedish motorcycle claims, notebook 11) | Phases 2-3: local thresholds and pilot data |
| Telematics and claims from the **same period** | Phase 3: score early months, predict later claims |
| Event rates depend on traffic and device (Quito 26-36 vs 3.7 harsh brakes per 1,000 km) | Phase 2: calibrate on local trips |
| OJK band is **one example**; coaching and switching effects are **scenarios** | Phase 0: real bands; phase 3: randomised coaching |
| A pilot has **few claims** (5,000 policies ≈ 250-500 claims, credibility Z ≈ 0.5-0.7) | Phase 4: credibility-weighted refit |

| Phase | Duration | Outcome |
|---|---|---|
| 0 · Discovery and data audit | 4-6 weeks | Data quality report, data protection impact assessment (UU No. 27/2022) |
| 1 · Pricing diagnostic on the insurer's own data | 8-10 weeks | GLM of the current tariff, cross-subsidy within bands, renewal review list: **first value at about month 4** |
| 2 · Pilot set-up | 2-3 months | Vendor, consent flow, event thresholds for cars and motorcycles |
| 3 · Telematics pilot with randomised coaching | 6-12 months | Local evidence that scores rank claims; measured coaching effect |
| 4 · Refit, sign-off, OJK product process | 3-4 months | Filed telematics tariff, **17-23 months from start** |
| 5 · Launch and monitoring | ongoing | Quarterly A/E and calibration, annual refit |

<p align="center"><img src="reports/figures/17_adoption_roadmap.png" width="90%"></p>

## 10. Reproducing the study

```bash
git clone https://github.com/annisautama/Portofolio.git
cd Portofolio/projects/supervised-learning/classification/telematics-motor-pricing
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py
```

| Task | Command |
|---|---|
| Run the whole study (cross-validation, models, tariff, metrics; about 4 minutes) | `python -m src.train` |
| External benchmark on real claims (about 5 minutes) | `python -m src.benchmark` |
| Score decomposition and discrimination-free pricing | `python -m src.diagnostics` |
| Regional benchmarks: Swedish motorcycles, Singapore | `python -m src.regional` |
| Roadmap chart and pilot credibility table | `python scripts/make_roadmap.py` |
| Explore the notebooks (after the steps above) | `jupyter notebook`, then 01 → 11 |
| Launch the tariff card | `streamlit run app/app.py` |
| Run tests | `pytest` |
| Docker | `docker compose up --build` → http://localhost:8501 |

> On macOS, LightGBM needs OpenMP (`libomp`).

```text
telematics-motor-pricing/
├── README.md · CITATION.cff
├── requirements.txt · requirements-app.txt · requirements-test.txt · setup.py
├── Dockerfile · docker-compose.yml
├── docs/technical_report.pdf/.md  # paper-style report: methodology, formulas, results, discussion
├── docs/adoption_roadmap.md       # what an insurer adds, phases, durations, team, pilot credibility
├── data/README.md                 # sources, checksums, download instructions (raw data not redistributed)
├── scripts/download_data.py       # claims portfolio (SHA-256 checked), raw POLIDriving trips, freMTPL2 benchmark
├── scripts/make_roadmap.py        # roadmap chart and pilot credibility table
├── notebooks/
│   ├── 01_business_problem_and_data
│   ├── 02_from_sensor_data_to_rating_variables
│   ├── 03_current_tariff_without_telematics
│   ├── 04_value_of_telematics
│   ├── 05_champion_tariff
│   ├── 06_challenger_and_validation
│   ├── 07_tariff_implementation
│   ├── 08_indonesia_business_case
│   ├── 09_benchmark_on_real_claims
│   ├── 10_methods_from_the_literature
│   └── 11_closer_to_indonesia
├── src/
│   ├── settings.py      # paths, sources, rating-factor groups, GLM formulas, OJK band, market context
│   ├── data.py          # download + checksum, quality flags, cluster-grouped folds
│   ├── sensor.py        # raw 1 Hz trips → harsh events, rating variables, credibility
│   ├── features.py      # log transforms, age bands, exposure offset
│   ├── models.py        # Poisson / gamma GLMs, LightGBM with offset and balance property
│   ├── metrics.py       # Poisson deviance, Lorenz / Gini, cluster bootstrap, calibration, double lift
│   ├── actuarial.py     # rating factor table, one-way A/E, dislocation, off-balance
│   ├── tariff.py        # GLM exported as a JSON tariff card; quote explanation
│   ├── pricing_id.py    # OJK band, cross-subsidy, adverse selection, Rupiah impact
│   ├── style.py         # plot style
│   ├── train.py         # the whole study: python -m src.train
│   ├── benchmark.py     # same pipeline on real claims (freMTPL2): python -m src.benchmark
│   ├── diagnostics.py   # score decomposition, discrimination-free pricing: python -m src.diagnostics
│   └── regional.py      # motorcycles (Sweden) and Singapore benchmarks: python -m src.regional
├── models/
│   ├── pricing_models.joblib          # champion, challenger, benchmark GLMs, severity models
│   └── telematics_tariff_card.json    # champion tariff used by the app
├── reports/
│   ├── executive_summary.md · executive_summary_deck.pptx / .pdf · model_card.md
│   ├── rating_factor_table.csv · sensor_driver_rating_variables.csv
│   ├── pricing_metrics.json · pricing_cv_folds.csv · benchmark_fremtpl2.json
│   └── figures/                       # 19 figures
├── app/app.py           # Streamlit tariff card
└── tests/               # 28 pytest tests
```

## References

- Boucher, J.-P., Côté, S., & Guillen, M. (2017). Exposure as duration and distance in telematics motor insurance using generalized additive models. *Risks*, 5(4), 54.
- Duval, F., Boucher, J.-P., & Pigeon, M. (2024). Telematics combined actuarial neural networks for cross-sectional and longitudinal claim count data. *ASTIN Bulletin*, 54, 239-262.
- Dutang, C., & Charpentier, A. (2024). *CASdatasets: Insurance datasets* (R package), data set freMTPL2freq.
- Fissler, T., Lorentzen, C., & Mayer, M. (2023). Model comparison and calibration assessment: user guide for consistent scoring functions in machine learning and actuarial practice. arXiv:2202.12780.
- Frees, E. W., & Valdez, E. A. (2008). Hierarchical insurance claims modeling. *Journal of the American Statistical Association*, 103, 1457-1469.
- Gao, G., Wang, H., & Wüthrich, M. V. (2021). Boosting Poisson regression models with telematics car driving data. *Machine Learning*.
- Gunawan, Faizal, & Susyanto (2024). Adapting the insurance pricing model for distribution channel expansion using the Bayesian GLM. *Operations Research and Decisions*, 34(4).
- Goldburd, M., Khare, A., Tevet, D., & Guller, D. (2020). *Generalized Linear Models for Insurance Rating* (CAS Monograph 5, 2nd ed.).
- Guillen, M., Nielsen, J. P., & Pérez-Marín, A. M. (2021). Near-miss telematics in motor insurance. *Journal of Risk and Insurance*, 88(3), 569-589.
- Lindholm, M., Richman, R., Tsanakas, A., & Wüthrich, M. V. (2022). Discrimination-free insurance pricing. *ASTIN Bulletin*, 52(1), 55-89.
- Marcillo, P. et al. (2024). POLIDriving: A Public-Access Driving Dataset for Road Traffic Safety Analysis. *Applied Sciences*, 14(14), 6300.
- Noll, A., Salzmann, R., & Wüthrich, M. V. (2018). Case study: French motor third-party liability claims. SSRN 3164764.
- Ohlsson, E., & Johansson, B. (2010). *Non-Life Insurance Pricing with Generalized Linear Models*. Springer.
- Otoritas Jasa Keuangan. SEOJK 6/SEOJK.05/2017 on premium rates for property and motor vehicle insurance.
- Plotly (2026). What's new in scikit-learn 1.10: categorical random forests, lasso GLMs, and more. https://plotly.com/blog/scikit-learn-1-10/
- So, B., Boucher, J.-P., & Valdez, E. A. (2021). Synthetic Dataset Generation of Driver Telematics. *Risks*, 9(4), 58.
- Verbelen, R., Antonio, K., & Claeskens, G. (2018). Unravelling the predictive power of telematics data in car insurance pricing. *JRSS Series C*, 67(5), 1275-1304.
- Wüthrich, M. V., & Merz, M. (2023). *Statistical Foundations of Actuarial Learning and its Applications*. Springer.

## How to cite

```bibtex
@techreport{berliana2026telematics,
  author      = {Annisa Utama Berliana},
  title       = {Telematics Motor Insurance Pricing under Regulated Tariff Bands: A Claim-Frequency Study with an Indonesian Business Case},
  year        = {2026},
  type        = {Technical report},
  url         = {https://github.com/annisautama/Portofolio/tree/main/projects/supervised-learning/classification/telematics-motor-pricing}
}
```

A machine-readable citation is in [`CITATION.cff`](CITATION.cff).

---

## Author

### Annisa Utama Berliana

`Machine Learning` · `Predictive Analytics` · `Actuarial Modelling` · `Explainable AI` · `MLOps` · `Data-driven Decision Making` · `Agentic AI` · `AI Engineering` · `Deep Learning`
