# Telematics Motor Insurance Pricing for Indonesia

### What driving data adds to a motor tariff, and how an Indonesian insurer can use it under OJK tariff bands

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Poisson_GLM-4051B5?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-Challenger-02569B?style=for-the-badge)
![Tests](https://img.shields.io/badge/Pytest-28_passing-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

| If you are... | Read |
|---|---|
| A manager or product owner (10 minutes) | 📊 [Slides (PDF)](reports/slides.pdf) |
| A pricing actuary or reviewer | 📄 [Technical report (PDF)](docs/technical_report.pdf) · ✅ [Model card and validation checklist](reports/model_card.md) |
| Deciding whether to adopt it | 🗺️ [Adoption roadmap](docs/adoption_roadmap.md): steps, duration, team |
| Checking the code | The [notebooks](#how-the-study-is-built) and [`src/`](src) |

---

## The question

Indonesian motor insurers price inside **OJK tariff bands** with a few factors (vehicle category, sum insured,
region). Today's tariff has no factor for **how the vehicle is driven**. This study adds those factors from telematics,
measures what they add, builds a **Poisson GLM tariff** an actuary can file, and shows where the value lies when the
price can only move inside a band.

| Factor group | In the champion tariff |
|---|---|
| **Driving behaviour** (pay-how-you-drive) | Harsh braking and harsh acceleration per 1,000 km |
| **Driving usage** (pay-as-you-drive) | Kilometres driven, share of days the car is used, share of driving in morning and evening rush hour and at weekends |
| Classical factors | Driver age, marital status, car use, region, car age, declared annual kilometres, years without a claim |

Gender and credit score are left out: gender adds nothing once driving is known, and credit scores are not available
to Indonesian motor insurers.

## The answer in five findings

1. **Telematics doubles risk ranking.** Gini of claim frequency **0.27 → 0.56** with the same GLM (+0.29, 95 % CI
   0.26 to 0.32). The riskiest 10 % of drivers claim **60 times** as often as the safest 10 %.
2. **A transparent GLM is enough.** Without gender and credit score (not usable in Indonesia) the tariff keeps 0.55;
   gradient boosting adds only +0.022. Doubling harsh braking means ×1.35 expected claims.
3. **The method holds on real claims.** On 678,013 real French policies the same pipeline is calibrated (0.92-1.04 by
   decile), and on real motorcycle claims location (×4.3) and owner age (×5.8) dominate.
4. **Under OJK bands, value lies outside the price.** The band moves the premium by only ±3.8 %. The value comes from
   keeping good risks (claims ratio 40 % → 48 % if half the safe drivers leave for a competitor), coaching
   (≈ Rp 23 billion per Rp 1 trillion of premium, scenario) and underwriting.
5. **Relativities must be refitted locally.** Drivers in Quito record 26-36 harsh brakes per 1,000 km against a
   portfolio median of 3.7. An Indonesian pilot is needed before pricing: the [roadmap](docs/adoption_roadmap.md) gives
   **first value in about 4 months** and **a filed telematics tariff in 17-23 months**.

<p align="center"><img src="reports/figures/05_gini_by_data_layer.png" width="48%"> <img src="reports/figures/13_cross_subsidy_quintiles.png" width="48%"></p>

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

**Part B · Does it hold?** (real claims)

| Notebook | Question |
|---|---|
| [09 · Benchmark on real claims](notebooks/09_benchmark_on_real_claims.ipynb) | Does the pipeline work on 678,013 real policies (freMTPL2)? |
| [10 · Methods from the literature](notebooks/10_methods_from_the_literature.ipynb) | Is the gain ranking or calibration? Is the tariff fair without gender? |
| [11 · Closer to Indonesia](notebooks/11_closer_to_indonesia.ipynb) | What drives real motorcycle claims, and claims in Southeast Asia? |

## Limitations

All of them come from one gap: **no Indonesian claims and no Indonesian driving data are public.**

- The telematics portfolio is synthetic and Canadian: relative effects transfer, levels do not.
- It has no motorcycles; real Swedish motorcycle claims (notebook 11) partly fill the gap.
- Telematics and claims come from the same period; a production tariff must use past driving.
- The OJK band is one published example; coaching and switching effects are scenarios.

Each limitation is assigned to the roadmap phase that resolves it in the [adoption roadmap](docs/adoption_roadmap.md).

## Reproduce

```bash
git clone https://github.com/annisautama/Portofolio.git
cd Portofolio/projects/supervised-learning/classification/telematics-motor-pricing
pip install -r requirements.txt
python scripts/reproduce.py      # downloads and verifies the data, reruns every result (about 12 minutes)
```

Then open the notebooks (`jupyter notebook`), the tariff card app (`streamlit run app/app.py`), or run the tests
(`pytest`). On macOS, LightGBM needs OpenMP (`libomp`).

```text
telematics-motor-pricing/
├── docs/          technical_report.pdf (.md) · adoption_roadmap.md
├── reports/       slides.pdf (.pptx) · model_card.md · rating_factor_table.csv · figures/ · metrics/ (script outputs)
├── notebooks/     01-08 the tariff · 09-11 checks on real claims
├── src/           the pipeline: data, sensor, models, metrics, actuarial, tariff, pricing_id, train,
│                  benchmark, diagnostics, regional
├── scripts/       reproduce.py · download_data.py · make_roadmap.py
├── models/        telematics_tariff_card.json (used by the app) · pricing_models.joblib
├── app/           Streamlit tariff card
├── tests/         28 tests
└── data/README.md sources, licences and checksums (raw data is downloaded, not stored)
```

## Key references

- So, B., Boucher, J.-P., & Valdez, E. A. (2021). Synthetic dataset generation of driver telematics. *Risks*, 9(4), 58.
- Verbelen, R., Antonio, K., & Claeskens, G. (2018). Unravelling the predictive power of telematics data in car insurance pricing. *JRSS C*, 67(5), 1275-1304.
- Guillen, M., Nielsen, J. P., & Pérez-Marín, A. M. (2021). Near-miss telematics in motor insurance. *Journal of Risk and Insurance*, 88(3), 569-589.
- Goldburd, M., Khare, A., Tevet, D., & Guller, D. (2020). *Generalized Linear Models for Insurance Rating* (CAS Monograph 5, 2nd ed.).
- Lindholm, M., Richman, R., Tsanakas, A., & Wüthrich, M. V. (2022). Discrimination-free insurance pricing. *ASTIN Bulletin*, 52(1), 55-89.
- Wüthrich, M. V., & Merz, M. (2023). *Statistical Foundations of Actuarial Learning and its Applications*. Springer.

The full list is in the [technical report](docs/technical_report.md#references).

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

---

**Annisa Utama Berliana** · `Actuarial Modelling` · `Machine Learning` · `Predictive Analytics` · `Explainable AI`
