# Telematics Motor Insurance Pricing for Indonesia

### From raw driving data to a tariff a pricing actuary can file, validate and explain

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Poisson_GLM-4051B5?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-Challenger-02569B?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Tariff_Card-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-20_passing-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

---

## The problem

Indonesian motor insurers price inside **OJK tariff bands** (SEOJK 6/SEOJK.05/2017) using a few factors: vehicle
category, sum insured and region (*wilayah*). None of them describes **how the car is driven**. Two customers with the
same car in the same city pay almost the same premium, even if one brakes hard ten times more often than the other.
This creates three business problems:

| Problem | What it costs the insurer |
|---|---|
| **Cross-subsidy** | Safe drivers overpay for risky ones; the riskiest fifth of a book can run a claims ratio above 100 % |
| **Adverse selection** | Telematics products already exist in Indonesia. Once a competitor can recognise safe drivers, they leave, and the insurer without the data keeps the risky ones |
| **No lever on claims** | Without behaviour data, an insurer can only reprice risk, never reduce it |

## Who uses this

| User | What they need | Where it is |
|---|---|---|
| **Pricing actuary** (primary) | A Poisson GLM tariff with relativities, validation, rating tables, dislocation and off-balance | Notebooks 03-07, `reports/rating_factor_table.csv`, `models/telematics_tariff_card.json` |
| Underwriting | Which customers to review at renewal; how a quote is built | Notebook 08, Streamlit tariff card |
| Product / management | Whether telematics is worth a pilot under OJK rules | Notebook 08, executive summary and deck |
| Telematics / data team | How raw sensor data becomes rating variables, and how much driving is needed | Notebook 02, `src/sensor.py` |

## The solution

```mermaid
flowchart LR
    A[Raw 1 Hz sensor data<br/>speed, time] -->|event detection<br/>notebook 02| B[Rating variables<br/>km, rush-hour share,<br/>harsh brakes per 1,000 km]
    B --> C[Champion tariff<br/>Poisson GLM, no gender,<br/>no credit score<br/>notebooks 03-05]
    C -->|validated against| D[Challenger<br/>LightGBM Poisson<br/>notebook 06]
    C --> E[Implementation pack<br/>rating table, one-way A/E,<br/>dislocation, off-balance<br/>notebook 07]
    C --> F[Indonesia business case<br/>OJK band, adverse selection,<br/>coaching, pilot plan<br/>notebook 08]
```

The tariff is fitted on **100,000 insurance policies with claims** (So, Boucher & Valdez, *Risks* 2021), synthesised from
a real Canadian usage-based insurance portfolio. The raw-data step uses real second-by-second trips from Quito
(POLIDriving, Marcillo et al. 2024). Every result is **out-of-fold** under a cross-validation designed for this data
(see [Evaluation design](#evaluation-design-a-trap-in-synthetic-data)).

## Key results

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
| Indonesia: coaching what-if (harsh events −20 % in the riskiest fifth) | claims **−5.7 %** ≈ **Rp 23 billion** per Rp 1 trillion of premium |
| Raw sensor data: harsh brakes per 1,000 km, Quito drivers vs portfolio median | **26-36 vs 3.7**: relativities must be recalibrated locally |

**In one sentence:** telematics doubles an insurer's ability to rank claim risk, a transparent GLM captures almost all of
it, and under OJK bands the value comes from **risk selection, loss prevention and underwriting** rather than price.

📊 [Executive deck (PDF)](reports/executive_summary_deck.pdf) · [PowerPoint](reports/executive_summary_deck.pptx) ·
📄 [Executive summary](reports/executive_summary.md) · [Model card](reports/model_card.md) ·
📋 [Rating factor table (CSV)](reports/rating_factor_table.csv)

---

## Is this a real problem in Indonesia?

Yes, and it is becoming more pressing:

* **Size.** Motor is one of the largest general-insurance lines, about **Rp 20 trillion** of premium in 2024 (AAUI). Its
  claims ratio was about **40 %** in the first three quarters of 2025 (Rp 5.63 T claims on Rp 14.11 T premium).
* **Regulated prices.** OJK sets a lower and upper rate per vehicle category and *wilayah*. Insurers compete inside a
  narrow band, so they cannot price their way out of a bad mix of risks: **selecting and keeping good risks** matters more.
* **Telematics has arrived.** Products that pair motor cover with a driving score already exist (for example MSIG
  FlexPro U-Drive). The adverse-selection risk for insurers without such data is real.
* **Data law.** UU No. 27/2022 on Personal Data Protection (UU PDP) requires explicit consent for driving and location
  data, which shapes how a pilot must be designed (notebook 08).

What this project cannot show is the **level** of Indonesian risk: the claims data is Canadian and synthetic. It shows
the method, the relative effects and the business mechanics, and it ends with a pilot design that produces local data.

---

## Walkthrough

### 01 · Business problem and data · [notebook](notebooks/01_business_problem_and_data.ipynb)

100,000 policies, 86,024 policy-years and 4,494 claims, with 10 traditional rating factors, 16 usage variables and 22
near-miss behaviour variables. Data quality: 408 claims without an amount (kept for frequency only), 140 very-low-mileage
policies with capped event rates (log-transformed).

#### Evaluation design: a trap in synthetic data

The portfolio was generated with **SMOTE**, which interpolates new records between real ones, so **72 % of claimants have
another claimant as nearest neighbour** (base rate 4 %). A random split leaks those neighbourhoods into the test set. Every
model is therefore evaluated with **5-fold cross-validation grouped by 1,000 feature-space clusters**: the nearest-neighbour
"prediction" drops from AUC 0.84 to 0.63.

<p align="center"><img src="reports/figures/01_smote_neighbourhoods.png" width="80%"></p>

### 02 · From raw sensor data to rating variables · [notebook](notebooks/02_from_sensor_data_to_rating_variables.ipynb)

A tariff never sees raw signals. Real 1 Hz trips from four Quito drivers are turned into the **same rating variables** the
portfolio uses, with the same definition: a harsh brake is a speed drop of at least 8 mph (12.9 km/h) within one second.

<p align="center"><img src="reports/figures/02_raw_trip_harsh_events.png" width="80%"></p>

Two lessons for a pilot:

* **Event rates are local.** The Quito drivers record **26-36 harsh brakes per 1,000 km** (one driver none) against a
  portfolio median of 3.7, which would put them in the riskiest 2 % of the Canadian book. Smoothing the signal does not
  change this. Dense urban traffic produces more events at the same risk, so **relativities cannot be copied from another
  market**: recalibrate thresholds or, better, refit on local claims.
* **Credibility takes kilometres.** At a typical rate of 4 harsh brakes per 1,000 km, about **15,000 km** of driving are
  needed to know a driver's rate within ±25 % (limited-fluctuation credibility, 61 events). Score new customers after 3-6
  months and blend with the portfolio rate meanwhile.

<p align="center"><img src="reports/figures/03_sensor_vs_portfolio.png" width="70%"></p>

### 03 · The tariff without telematics · [notebook](notebooks/03_current_tariff_without_telematics.ipynb)

A Poisson GLM on all traditional factors reaches a **Gini of 0.27**. LightGBM on the same factors is no better (0.25).
Gender is not significant (likelihood-ratio p = 0.63), as Verbelen, Antonio & Claeskens (2018) found once telematics is used.

### 04 · The value of telematics · [notebook](notebooks/04_value_of_telematics.ipynb)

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
near-miss behaviour adds a further significant step (cluster bootstrap).

### 05 · The champion tariff · [notebook](notebooks/05_champion_tariff.ipynb)

The filed tariff is a **Poisson GLM with log(exposure) offset**, following the near-miss pricing of Guillen, Nielsen &
Pérez-Marín (2021). It drops **gender** (not needed) and **credit score** (not available to Indonesian motor insurers),
at a cost of only 0.011 Gini.

| Telematics factor | Effect on expected claims |
|---|---|
| Harsh braking per 1,000 km | doubling → **×1.35** |
| Harsh acceleration per 1,000 km | doubling → ×1.10 |
| Kilometres driven | doubling → ×1.74 (less than proportional) |
| Share of days the car is used | 75 % vs 49 % (median) → ×1.21 |

<p align="center"><img src="reports/figures/07_harsh_braking_dose_response.png" width="60%"></p>

The GLM is exported as a **tariff card** (`models/telematics_tariff_card.json`): coefficients plus the portfolio's rate
distribution, evaluable without statsmodels by a rating engine or the app.

### 06 · Challenger and validation · [notebook](notebooks/06_challenger_and_validation.ipynb)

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

### 07 · Tariff implementation · [notebook](notebooks/07_tariff_implementation.ipynb)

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

### 08 · Indonesia business case · [notebook](notebooks/08_indonesia_business_case.ipynb)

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

### Streamlit tariff card

`streamlit run app/app.py` quotes one policy: expected claims, risk percentile, rate inside the OJK band, annual premium
in Rupiah, a coaching what-if, and each factor's multiplier against the portfolio's typical policy. Driving behaviour can
be entered by hand or taken from a POLIDriving driver measured in notebook 02.

---

## Project structure

```text
usage-based-insurance-driver-risk/
├── README.md
├── requirements.txt · requirements-app.txt · requirements-test.txt · setup.py
├── Dockerfile · docker-compose.yml
├── data/README.md                 # sources, checksums, download instructions (raw data not redistributed)
├── scripts/download_data.py       # policy and claims portfolio (SHA-256 checked) + raw POLIDriving trips
├── notebooks/
│   ├── 01_business_problem_and_data
│   ├── 02_from_sensor_data_to_rating_variables
│   ├── 03_current_tariff_without_telematics
│   ├── 04_value_of_telematics
│   ├── 05_champion_tariff
│   ├── 06_challenger_and_validation
│   ├── 07_tariff_implementation
│   └── 08_indonesia_business_case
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
│   └── train.py         # the whole study: python -m src.train
├── models/
│   ├── pricing_models.joblib          # champion, challenger, benchmark GLMs, severity models
│   └── telematics_tariff_card.json    # champion tariff used by the app
├── reports/
│   ├── executive_summary.md · executive_summary_deck.pptx / .pdf · model_card.md
│   ├── rating_factor_table.csv · sensor_driver_rating_variables.csv
│   ├── pricing_metrics.json · pricing_cv_folds.csv
│   └── figures/                       # 15 figures
├── app/app.py           # Streamlit tariff card
└── tests/               # 20 pytest tests
```

## Getting started

```bash
git clone https://github.com/annisautama/Portofolio.git
cd Portofolio/projects/supervised-learning/classification/usage-based-insurance-driver-risk
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py
```

| Task | Command |
|---|---|
| Run the whole study (cross-validation, models, tariff, metrics; about 4 minutes) | `python -m src.train` |
| Explore the notebooks (after the study) | `jupyter notebook`, then 01 → 08 |
| Launch the tariff card | `streamlit run app/app.py` |
| Run tests | `pytest` |
| Docker | `docker compose up --build` → http://localhost:8501 |

> On macOS, LightGBM needs OpenMP (`libomp`).

## Limitations

- The claims portfolio is **synthetic** (SMOTE + neural network) and **Canadian**. Relative effects transfer more safely
  than levels; Indonesian traffic, motorcycles and claim costs differ.
- Telematics and claims are observed in the **same period**. A production tariff must use the previous period's driving.
- The raw-data step uses **four drivers** in Quito: it demonstrates the method and the calibration problem, not a
  driver-level risk estimate.
- The OJK band is **one published example**; real bands depend on vehicle category and *wilayah*. The coaching and
  switching effects are **scenarios**, not causal estimates.
- Likelihood-ratio p-values are optimistic under the SMOTE structure, so model comparisons use the cluster bootstrap.

## References

- So, B., Boucher, J.-P., & Valdez, E. A. (2021). Synthetic Dataset Generation of Driver Telematics. *Risks*, 9(4), 58.
- Verbelen, R., Antonio, K., & Claeskens, G. (2018). Unravelling the predictive power of telematics data in car insurance pricing. *JRSS Series C*, 67(5), 1275-1304.
- Guillen, M., Nielsen, J. P., & Pérez-Marín, A. M. (2021). Near-miss telematics in motor insurance. *Journal of Risk and Insurance*, 88(3), 569-589.
- Gao, G., Wang, H., & Wüthrich, M. V. (2021). Boosting Poisson regression models with telematics car driving data. *Machine Learning*.
- Duval, F., Boucher, J.-P., & Pigeon, M. (2024). Telematics combined actuarial neural networks for cross-sectional and longitudinal claim count data. *ASTIN Bulletin*, 54, 239-262.
- Marcillo, P. et al. (2024). POLIDriving: A Public-Access Driving Dataset for Road Traffic Safety Analysis. *Applied Sciences*, 14(14), 6300.
- Otoritas Jasa Keuangan. SEOJK 6/SEOJK.05/2017 on premium rates for property and motor vehicle insurance.

---

## Author

### Annisa Utama Berliana

`Machine Learning` · `Predictive Analytics` · `Actuarial Modelling` · `Explainable AI` · `MLOps` · `Data-driven Decision Making` · `Agentic AI` · `AI Engineering` · `Deep Learning`
