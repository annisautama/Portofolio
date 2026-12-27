# Telematics Motor Insurance Pricing for Indonesia

### Your motor tariff cannot see how your customers drive. Your competitors' soon will.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Poisson_GLM-4051B5?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-Challenger-02569B?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Tariff_Card-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
[![Code style: ruff](https://img.shields.io/badge/Code_style-PEP_8_%C2%B7_ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)](pyproject.toml)
[![Tests](https://img.shields.io/github/actions/workflow/status/annisautama/Portofolio/telematics-motor-pricing-tests.yml?branch=main&style=for-the-badge&logo=pytest&logoColor=white&label=Tests)](https://github.com/annisautama/Portofolio/actions/workflows/telematics-motor-pricing-tests.yml)

<p align="center"><img src="reports/figures/00_overview.png" width="100%"></p>

Indonesian motor insurers price inside **OJK tariff bands** on vehicle, sum insured and region. Two customers with the
same car in the same *wilayah* pay the same premium, even if one brakes hard twenty times a week and the other never
does. This project puts driving data into a tariff an actuary can file, tests it on real claims, and works out what it
is worth to an Indonesian insurer, in Rupiah.

| Deliverable | For | What it is |
|---|---|---|
| 📊 [Business briefing (PDF, 14 slides)](reports/slides.pdf) | Management, product, underwriting | The case for an insurer: evidence, value under OJK bands, the first step |
| 🧪 [Notebooks 01-12](#how-the-study-is-built) | Pricing actuaries, data scientists | The analysis step by step, with code and the reasoning behind each choice |
| 🗺️ [Adoption roadmap](docs/adoption_roadmap.md) | The adoption decision | Phases, durations, team, decision gates |
| ✅ [Model card](reports/model_card.md) | Model risk, audit | 13-point validation checklist with evidence |

## How I approached the problem

1. **Business problem.** Inside OJK bands, safe drivers subsidise risky ones and an insurer cannot see who is who.
2. **A question an insurer can act on.** Does driving data rank claim risk better, and can it go into a tariff an
   actuary and OJK accept?
3. **Data that can answer it, and its limits.** No public Indonesian claims exist, so each result uses the data that
   can support it, and the Indonesian numbers are marked as scenarios ([evidence map](#what-is-real-and-what-is-a-scenario)).
4. **A model chosen for the decision, not for the leaderboard.** A Poisson GLM, because a filed tariff must be
   explainable factor by factor; machine learning is the challenger that checks what the GLM misses.
5. **Validation designed around the data's weakness.** The portfolio was generated with SMOTE, so a random split leaks
   near-copies into the test set; every model is scored on cluster-grouped folds and rechecked on real claims.
6. **Value under the real constraint.** The band limits the price to ±3.8 %, so the value is measured where it can
   arise: selection, prevention, underwriting.
7. **A next step that needs no leap of faith.** A 4-month diagnostic on the insurer's own data, before any device.

## Traditional rating vs data-driven pricing

This is not a case against actuarial work: the filed tariff is still a GLM signed off by an actuary. Data science adds
three things around it: **new data**, **stricter validation** and **engineering that makes the tariff reproducible and
deployable**.

| | Traditional motor rating | Data-driven pricing (this project) |
|---|---|---|
| **Data** | Declared once at quotation: vehicle, region, sum insured | Plus measured behaviour: kilometres, time of day, harsh braking, from 1 Hz signals |
| **Rating factors** | Proxies for risk (age, region) | Direct measures of how the vehicle is used and driven |
| **Model** | GLM and judgement | GLM champion, plus a machine-learning challenger that shows what the GLM misses |
| **Validation** | Fit and actual-vs-expected on the same data | Grouped cross-validation, bootstrap intervals, score decomposition, benchmark on real claims |
| **Fairness** | Leave protected factors out | Also test whether other factors act as a proxy (discrimination-free pricing) |
| **Role of the insurer** | Price the risk, pay the claims | Also reduce the risk: driver feedback and coaching |
| **Delivery** | Spreadsheets, yearly review | Tested pipeline, tariff exported as JSON for a rating engine, quote app, one-command rerun |

---

## What the data reveals

### 1 · Driving data doubles risk ranking. The algorithm hardly matters.

<p align="center"><img src="reports/figures/05_gini_by_data_layer.png" width="60%"></p>

- Same Poisson GLM, Gini of claim frequency **0.27 → 0.55** once driving data is added (+0.28, 95 % CI 0.25 to 0.31).
- **How much** people drive brings most of the gain; **how** they drive (harsh braking, near misses) adds a further
  significant step.
- Kilometres driven are only known at the end of the period, so the full gain needs a **pay-per-km** premium. With
  information known when the policy starts (declared kilometres, driving style from earlier months), the Gini rises
  0.22 → 0.29 ([leakage checks](#overfitting-and-leakage-checks)).
- Machine learning on the same data gains only **+0.02**. The data adds 13 times more than the algorithm.

### 2 · A tariff an actuary can read line by line

<p align="center"><img src="reports/figures/07_harsh_braking_dose_response.png" width="60%"></p>

| Driving factor | Effect on expected claims |
|---|---|
| Harsh braking per 1,000 km | doubling → **×1.35** (×1.21-1.28 if a crash itself recorded one or two brakes) |
| Harsh acceleration per 1,000 km | doubling → ×1.10 |
| Kilometres driven | doubling → ×1.74 (less than proportional: kilometres are exposure, not only risk) |
| Share of days the car is used | 75 % vs 49 % → ×1.21 |

- The riskiest 10 % of drivers claim **60 times** as often as the safest 10 %; observed / expected stays within
  0.87-1.22 in every decile.
- No gender and no credit score. Gender adds nothing once driving is known (p = 0.40), and the tariff stays within
  2.4 % of a **discrimination-free premium** (Lindholm, Richman, Tsanakas & Wüthrich, 2022).

### 3 · From a phone to a rating factor, but the rates are local

<p align="center"><img src="reports/figures/02_raw_trip_harsh_events.png" width="75%"></p>

- Real 1 Hz trips from Quito turn into the same rating factors with one rule: a harsh brake is a drop of 12.9 km/h
  within one second.
- Quito drivers record **26-36 harsh brakes per 1,000 km** against a portfolio median of 3.7. Dense traffic makes more
  events at the same risk, so **thresholds and relativities must be set on Indonesian traffic**, not copied.
- About 15,000 km of driving are needed to know a driver's rate within ±25 %: score new customers after 3-6 months.

### 4 · It holds on 678,013 real policies

<p align="center"><img src="reports/figures/16_benchmark_real_claims.png" width="85%"></p>

- The same code on **freMTPL2**, the standard public benchmark of actuarial learning: calibrated within 0.92-1.04 in
  every decile, Gini 0.29 (GLM) and 0.35 (LightGBM).
- An independent run on the same data (Plotly, scikit-learn 1.10) reports Poisson deviance 0.590 for a lasso GLM and
  0.575 for a random forest; here 0.594 and 0.573.
- The score decomposition of Fissler, Lorentzen & Mayer (2023) confirms the gain is **better ranking**, not better
  calibration: discrimination ×4.3, miscalibration unchanged.

### 5 · Motorcycles: where the bike is parked matters most

<p align="center"><img src="reports/figures/19_regional_benchmarks.png" width="85%"></p>

- Real Swedish motorcycle claims (62,436 policies): big-city centre **×4.3**, owners aged 16-25 **×5.8**; the bonus
  class adds nothing. Theft does not respond to driving style.
- For Indonesia's two-wheeler market, motorcycle telematics should add **location and parking** data, not only harsh
  events.
- Singapore motor claims: a 50 % No Claims Discount halves claim frequency (×0.50).

### 6 · Under OJK bands, the value lies outside the price

<p align="center"><img src="reports/figures/15_adverse_selection.png" width="60%"></p>

| Lever | What it is worth |
|---|---|
| **Keep the good risks** | If 10 / 25 / 50 % of safe drivers leave for a telematics competitor, the claims ratio climbs 40 % → 41 / 44 / **48 %** |
| **Prevent losses** | Coaching that cuts harsh events by 20 % in the riskiest fifth ≈ **Rp 23 billion** less claims per Rp 1 trillion of premium (scenario) |
| **Underwrite** | Renewal review of the riskiest decile, deductibles, rewards outside the price, pay-per-km cover |

The band lets the premium move only **±3.8 %**, so pricing alone barely changes the 4 % to 114 % spread in claims ratio.

## What is real, and what is a scenario

No number in this project is presented as an Indonesian estimate. Each result rests on the data that can support it:

| Result | Data | Real? | Market |
|---|---|---|---|
| Driving data improves risk ranking; size of each driving factor | So, Boucher & Valdez (2021) | Synthetic, generated from a real insurer's book | Canada |
| ... the same direction on real telematics portfolios | Verbelen et al. (2018); Guillen et al. (2021) | Real, published | Europe |
| The GLM, the challenger and the validation work on real claims | freMTPL2 | **Real**, 678,013 policies | France |
| Raw signals become rating factors; event rates are local | POLIDriving | **Real** trips, 4 drivers | Ecuador |
| What drives motorcycle and Southeast Asian claims | Wasa motorcycles; Singapore motor | **Real** claims | Sweden, Singapore |
| Market size, claims ratio, tariff band | AAUI, OJK (SEOJK 6/2017) | **Real** public figures | Indonesia |
| Claims ratios by risk fifth, Rupiah value, effect of switching and coaching | Relative risk from the study applied to the Indonesian figures above | **Scenario** | Indonesia |
| Indonesian relativities and event thresholds | Not available publicly | **Needs the insurer's data**: phases 1-4 of the [roadmap](docs/adoption_roadmap.md) | Indonesia |

What transfers between markets is the **method** and the **direction** of the effects; the **levels** must be refitted
on local claims. That is why the first step for an insurer is a diagnostic on its own data.

Other limits to keep in mind:

- Driving and claims are observed in the same period. The checks above bound the effect; a pilot must still score
  earlier months and predict later claims.
- A pilot of 5,000 policies brings about 250-500 claims: enough for a small GLM blended with these results
  (credibility), not for a fully local model.
- The coaching and switching effects are assumptions, to be measured with a randomised pilot.

## Overfitting and leakage checks

<p align="center"><img src="reports/figures/21_leakage_checks.png" width="90%"></p>

| Risk | Test | Result |
|---|---|---|
| **Overfitting** | Fit on all data vs out of fold; claims per parameter | Champion Gini 0.551 vs **0.546**; 225 claims per parameter. No overfitting |
| **Leakage through synthetic neighbours** (data generated with SMOTE) | Keep 1,000 → 250 → 50 clusters together in cross-validation | Gini 0.546 → 0.545 → **0.543**. Negligible; a random split would inflate machine learning to 0.66 |
| **Leakage through timing: the crash itself** | Remove one or two harsh brakes per claim | Braking effect ×1.35 → ×1.28 → **×1.21**, still clearly above 1; Gini 0.546 → 0.536 |
| **Leakage through timing: kilometres** | Refit with information known when the policy starts | Gini **0.29** upfront vs 0.55 with measured kilometres |

**Design consequence.** Each product uses only the information it is entitled to:

| Product | Rating variables | Gini |
|---|---|---|
| Annual premium paid upfront | Classical factors, declared km, driving style from earlier months | 0.29 |
| Pay-per-km, settled monthly | The champion: plus kilometres and days actually driven | 0.55 |

Other safeguards: category levels, early stopping and the balance correction come from training folds only; no target
encoding; the GLM formulas follow the literature and were fixed before testing. Details in
[notebook 12](notebooks/12_overfitting_and_leakage_checks.ipynb).

## Try it: the tariff card

<p align="center"><img src="reports/figures/20_tariff_card_app.png" width="90%"></p>

`streamlit run app/app.py` quotes one policy: expected claims, risk percentile, rate inside the OJK band, premium in
Rupiah, a coaching what-if, and why the price is what it is, factor by factor.

## What an insurer gets

<p align="center"><img src="reports/figures/17_adoption_roadmap.png" width="90%"></p>

| When | What | Needs |
|---|---|---|
| **Month 4** | Pricing diagnostic on the insurer's own policies: cross-subsidy inside the bands, renewal review list | Policy and claims extract, no devices |
| **Month 12-19** | Telematics pilot (2,000-5,000 policies) with randomised coaching: local proof that scores rank claims | Smartphone app, consent under UU PDP |
| **Month 17-23** | A filed telematics tariff, validated against a 13-point checklist | Pilot claims, actuarial sign-off |

## Built on published research

| Paper | Used for |
|---|---|
| Verbelen, Antonio & Claeskens (2018), *JRSS C* · Guillen, Nielsen & Pérez-Marín (2021), *J. Risk Insur.* | Usage and near-miss rating factors in a Poisson GLM |
| So, Boucher & Valdez (2021), *Risks* | The 100,000-policy telematics portfolio |
| Lindholm, Richman, Tsanakas & Wüthrich (2022), *ASTIN Bulletin* | Fair without gender: discrimination-free pricing |
| Fissler, Lorentzen & Mayer (2023) | Is the gain in ranking or calibration? Score decomposition |
| Noll, Salzmann & Wüthrich (2018) · Wüthrich & Merz (2023) | Real-claims benchmark (freMTPL2) |
| Ohlsson & Johansson (2010) · Frees & Valdez (2008) | Real motorcycle and Singapore claims |
| Goldburd et al. (2020), CAS Monograph 5 | Tariff validation and implementation checklist |
| Gunawan, Faizal & Susyanto (2024), *Oper. Res. Decis.* | Indonesian motor pricing context |

## How the study is built

**Part A · The tariff** (synthetic telematics portfolio, 100,000 policies; So, Boucher & Valdez, 2021)

| Notebook | Question |
|---|---|
| [01 · Business problem and data](notebooks/01_business_problem_and_data.ipynb) | What is the problem, and why must validation be grouped? (the data was generated with SMOTE) |
| [02 · From sensor data to rating variables](notebooks/02_from_sensor_data_to_rating_variables.ipynb) | How do raw 1 Hz trips become rating variables, and how much driving is credible? |
| [03 · Current tariff without telematics](notebooks/03_current_tariff_without_telematics.ipynb) | How well does a classical tariff rank risk? |
| [04 · Value of telematics](notebooks/04_value_of_telematics.ipynb) | How much does driving data add? |
| [05 · Champion tariff](notebooks/05_champion_tariff.ipynb) | Which tariff should be filed, and what are its relativities? |
| [06 · Challenger and validation](notebooks/06_challenger_and_validation.ipynb) | Does it validate: calibration, double lift, severity, challenger? |
| [07 · Tariff implementation](notebooks/07_tariff_implementation.ipynb) | What happens at renewal: one-way fit, dislocation, off-balance? |
| [08 · Indonesia business case](notebooks/08_indonesia_business_case.ipynb) | What is it worth under OJK bands, in Rupiah? |

**Part B · Does it hold?** (real claims, and checks for overfitting and leakage)

| Notebook | Question |
|---|---|
| [09 · Benchmark on real claims](notebooks/09_benchmark_on_real_claims.ipynb) | Does the pipeline work on 678,013 real policies (freMTPL2)? |
| [10 · Methods from the literature](notebooks/10_methods_from_the_literature.ipynb) | Is the gain ranking or calibration? Is the tariff fair without gender? |
| [11 · Closer to Indonesia](notebooks/11_closer_to_indonesia.ipynb) | What drives real motorcycle claims, and claims in Southeast Asia? |
| [12 · Overfitting and leakage checks](notebooks/12_overfitting_and_leakage_checks.ipynb) | Does the tariff memorise, and does it use anything it could not know in time? |

## Reproduce

```bash
git clone https://github.com/annisautama/Portofolio.git
cd Portofolio/projects/supervised-learning/classification/telematics-motor-pricing
pip install -r requirements.txt
python scripts/reproduce.py      # downloads and verifies the data, reruns every result (about 20 minutes)
```

Then open the notebooks (`jupyter notebook`), the tariff card app (`streamlit run app/app.py`), or run the tests
(`pytest`). The code follows PEP 8, checked with `ruff check . && ruff format --check .` (configuration in
`pyproject.toml`; both checks also run in CI). On macOS, LightGBM needs OpenMP (`libomp`).

```text
telematics-motor-pricing/
├── docs/          adoption_roadmap.md
├── reports/       slides.pdf (.pptx) · model_card.md · rating_factor_table.csv · figures/ · metrics/ (script outputs)
├── notebooks/     01-08 the tariff · 09-11 checks on real claims · 12 overfitting and leakage
├── src/           the pipeline: data, sensor, models, metrics, actuarial, tariff, pricing_id, train,
│                  benchmark, diagnostics, regional, leakage
├── scripts/       reproduce.py · download_data.py · make_roadmap.py
├── models/        telematics_tariff_card.json (used by the app) · pricing_models.joblib
├── app/           Streamlit tariff card
├── tests/         31 tests
└── data/README.md sources, licences and checksums (raw data is downloaded, not stored)
```

## References

- Boucher, J.-P., Côté, S., & Guillen, M. (2017). Exposure as duration and distance in telematics motor insurance using generalized additive models. *Risks*, 5(4), 54.
- Dutang, C., & Charpentier, A. (2024). *CASdatasets: Insurance datasets* (R package).
- Fissler, T., Lorentzen, C., & Mayer, M. (2023). Model comparison and calibration assessment: user guide for consistent scoring functions in machine learning and actuarial practice. arXiv:2202.12780.
- Frees, E. W., & Valdez, E. A. (2008). Hierarchical insurance claims modeling. *Journal of the American Statistical Association*, 103, 1457-1469.
- Goldburd, M., Khare, A., Tevet, D., & Guller, D. (2020). *Generalized Linear Models for Insurance Rating* (CAS Monograph 5, 2nd ed.). Casualty Actuarial Society.
- Guillen, M., Nielsen, J. P., & Pérez-Marín, A. M. (2021). Near-miss telematics in motor insurance. *Journal of Risk and Insurance*, 88(3), 569-589.
- Gunawan, Faizal, & Susyanto (2024). Adapting the insurance pricing model for distribution channel expansion using the Bayesian GLM. *Operations Research and Decisions*, 34(4).
- Lindholm, M., Richman, R., Tsanakas, A., & Wüthrich, M. V. (2022). Discrimination-free insurance pricing. *ASTIN Bulletin*, 52(1), 55-89.
- Marcillo, P. et al. (2024). POLIDriving: A public-access driving dataset for road traffic safety analysis. *Applied Sciences*, 14(14), 6300.
- Noll, A., Salzmann, R., & Wüthrich, M. V. (2018). Case study: French motor third-party liability claims. SSRN 3164764.
- Ohlsson, E., & Johansson, B. (2010). *Non-Life Insurance Pricing with Generalized Linear Models*. Springer.
- Otoritas Jasa Keuangan (2017). SEOJK 6/SEOJK.05/2017 on premium rates for property and motor vehicle insurance.
- Plotly (2026). What's new in scikit-learn 1.10. https://plotly.com/blog/scikit-learn-1-10/
- So, B., Boucher, J.-P., & Valdez, E. A. (2021). Synthetic dataset generation of driver telematics. *Risks*, 9(4), 58.
- Verbelen, R., Antonio, K., & Claeskens, G. (2018). Unravelling the predictive power of telematics data in car insurance pricing. *JRSS Series C*, 67(5), 1275-1304.
- Wüthrich, M. V., & Merz, M. (2023). *Statistical Foundations of Actuarial Learning and its Applications*. Springer.

Datasets are downloaded from their publishers and are not redistributed here; sources and licences are listed in
[data/README.md](data/README.md). The text, code and figures in this project are my own work; published results are
cited where they are used.

---

**Annisa Utama Berliana** · `Actuarial Modelling` · `Machine Learning` · `Predictive Analytics` · `Explainable AI`
