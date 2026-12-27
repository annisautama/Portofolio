# Telematics Motor Insurance Pricing for Indonesia

### Your motor tariff cannot see how your customers drive. Your competitors' soon will.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Poisson_GLM-4051B5?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-Challenger-02569B?style=for-the-badge)
![Tests](https://img.shields.io/badge/Pytest-28_passing-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

<p align="center"><img src="reports/figures/00_overview.png" width="100%"></p>

Indonesian motor insurers price inside **OJK tariff bands** on vehicle, sum insured and region. Two customers with the
same car in the same *wilayah* pay the same premium, even if one brakes hard twenty times a week and the other never
does. This study puts driving data into a tariff an actuary can file, and measures what it is worth.

## What the data reveals

- **One flat price hides a 28× gap.** The safest fifth of drivers runs a claims ratio of **4 %**, the riskiest fifth
  **114 %**. The riskiest fifth pays 23 % of the premium and causes 65 % of the claims.
- **Driving data doubles risk ranking.** Gini **0.27 → 0.55** with the same GLM. The riskiest 10 % of drivers claim
  **60 times** as often as the safest 10 %. Doubling harsh braking means ×1.35 expected claims.
- **A transparent GLM is enough.** Machine learning adds only +0.02 Gini, so the filed tariff stays a GLM that an
  actuary, a reinsurer and OJK can read line by line. It uses no gender and no credit score, and stays within 2.4 % of
  a discrimination-free premium (Lindholm, Richman, Tsanakas & Wüthrich, 2022).
- **Under OJK bands the price moves only ±3.8 %, so the value lies elsewhere.** Keep the good risks: if half the safe
  drivers leave for a competitor with telematics, the claims ratio climbs **40 % → 48 %**. Coach the risky ones: 20 %
  fewer harsh events in the riskiest fifth ≈ **Rp 23 billion less claims per Rp 1 trillion of premium** (scenario).
- **It holds on real claims.** On **678,013 real policies** (freMTPL2) the same pipeline is calibrated within
  0.92-1.04 in every decile, in line with an independent run on the same data (Plotly, scikit-learn 1.10). On real
  motorcycle claims, location (×4.3) and young owners (×5.8) dominate: a lesson for Indonesia's two-wheeler market.

## What an insurer gets

| When | What | Needs |
|---|---|---|
| **Month 4** | Pricing diagnostic on the insurer's own policies: cross-subsidy inside the bands, renewal review list | Policy and claims extract, no devices |
| **Month 12-19** | Telematics pilot (2,000-5,000 policies) with randomised coaching: local proof that scores rank claims | Smartphone app, consent under UU PDP |
| **Month 17-23** | A filed telematics tariff, validated against a 13-point checklist | Pilot claims, actuarial sign-off |

Steps, durations and team per phase: [adoption roadmap](docs/adoption_roadmap.md).

| Read next | For |
|---|---|
| 📊 [Slides (PDF)](reports/slides.pdf) | Management, 10 minutes |
| 📄 [Technical report (PDF)](docs/technical_report.pdf) · ✅ [Model card](reports/model_card.md) | Pricing actuary, model validation |
| 🗺️ [Adoption roadmap](docs/adoption_roadmap.md) | The adoption decision |

## Built on published research

| Paper | Used for |
|---|---|
| Verbelen, Antonio & Claeskens (2018), *JRSS C* · Guillen, Nielsen & Pérez-Marín (2021), *J. Risk Insur.* | Usage and near-miss rating factors in a Poisson GLM |
| So, Boucher & Valdez (2021), *Risks* | The 100,000-policy telematics portfolio |
| Lindholm, Richman, Tsanakas & Wüthrich (2022), *ASTIN Bulletin* | Fair without gender: discrimination-free pricing |
| Fissler, Lorentzen & Mayer (2023) | Is the gain in ranking or calibration? Score decomposition |
| Noll, Salzmann & Wüthrich (2018) · Wüthrich & Merz (2023) | Real-claims benchmark (freMTPL2) |
| Goldburd et al. (2020), CAS Monograph 5 | Tariff validation and implementation checklist |
| Gunawan, Faizal & Susyanto (2024), *Oper. Res. Decis.* | Indonesian motor pricing context |

### Which driving factors are in the tariff

| Factor group | Factors |
|---|---|
| **Driving behaviour** (pay-how-you-drive) | Harsh braking and harsh acceleration per 1,000 km |
| **Driving usage** (pay-as-you-drive) | Kilometres driven, share of days the car is used, share of driving in rush hour and at weekends |
| Classical factors | Driver age, marital status, car use, region, car age, declared annual kilometres, years without a claim |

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
