# Model Card: Telematics Motor Tariff (Champion GLM) and Challenger

## Model details

| Item | Value |
|---|---|
| Task | Expected claim count per policy-year (frequency) and mean claim cost (severity) for private motor insurance |
| **Champion (filed tariff)** | Poisson GLM, log link, log(exposure) offset. Factors: marital status, car use, area, age band, car age, declared km, years without claims, measured km, share of days driven, rush-hour and weekend shares, harsh braking and harsh acceleration per 1,000 km. **No gender, no credit score** |
| Severity | Gamma GLM, log link, weighted by claim count, same classical factors |
| Challenger | LightGBM, Poisson objective, `init_score` = log(exposure) + intercept, early stopping, balance factor on validation; same information as the champion |
| Artifacts | `models/telematics_tariff_card.json` (champion coefficients + portfolio rate distribution), `models/pricing_models.joblib` (champion, challenger, benchmark GLMs, severity models), `reports/rating_factor_table.csv` |
| Author | Annisa Utama Berliana |

## Intended use

- **In scope:** demonstrating a telematics tariff method to a pricing actuary; risk segmentation, renewal review,
  coaching target selection and pilot design for an Indonesian motor insurer; pricing research inside OJK tariff bands.
- **Out of scope:** pricing real Indonesian policies before the tariff is refitted on local claims; any automated
  decision about an individual without actuarial and compliance review.

## Training data

So, Boucher & Valdez (2021): 100,000 synthetic policies, 86,024 policy-years, 4,494 claims, generated from a Canadian
usage-based insurance portfolio. Claimants cluster in feature space (SMOTE), so all evaluation is **5-fold
cross-validation grouped by 1,000 K-Means clusters**. Rating variables built from raw data (POLIDriving, four Quito
drivers) are used to demonstrate the data pipeline only, not to fit the tariff. The pipeline is benchmarked on real
claims (freMTPL2freq, 678,013 French motor policies; notebook 09).

## Evaluation (out-of-fold, all 100,000 policies)

| Model | Poisson deviance | Gini |
|---|---:|---:|
| GLM, traditional factors (benchmark) | 0.3122 | 0.265 |
| GLM, traditional + telematics (with gender and credit score) | 0.2712 | 0.558 |
| **Champion GLM (no gender, no credit score)** | **0.2735** | **0.546** |
| Challenger LightGBM (same information) | 0.2673 | 0.569 |

- Telematics vs traditional, same GLM: +0.293 Gini (cluster bootstrap 95 % CI 0.263 to 0.323).
- Cost of dropping gender and credit score: −0.011 (CI −0.016 to −0.007). Challenger over champion: +0.022 (CI 0.011 to 0.033).
- Calibration: observed / expected 0.87 to 1.22 per decile; riskiest / safest decile frequency ×60.
- One-way A/E: exact on categorical factors; 0.86-1.22 across harsh-braking bands and 0.79-1.11 across mileage bands
  (the log-linear form is too rigid; banding is the next step).
- Severity: gamma deviance 1.398 (null) → 1.349 (champion severity GLM). Pure premium Gini 0.43 (traditional) → 0.56.

## Validation checklist

Checks follow the structure of CAS Monograph 5 (Goldburd et al., 2020, *Generalized Linear Models for Insurance
Rating*). ✅ passed · ⚠️ passed with an action · ❌ not yet met. Method details: notebooks 05-12.

| # | Check | Result | Status | Evidence |
|---|---|---|:---:|---|
| 1 | Data quality and exposure | 86,024 policy-years; 408 claims without amount excluded from severity; extreme rates log-transformed | ✅ | Notebook 01 |
| 2 | Hold-out design, overfitting and leakage | 5-fold CV grouped by 1,000 clusters (nearest-neighbour AUC 0.84 → 0.63); Gini unchanged with 250 and 50 clusters (0.545, 0.543); fitted vs out-of-fold Gini 0.551 vs 0.546 | ✅ | Notebooks 01, 06, 12 |
| 3 | Factor significance and stability | Every relativity with a 95 % CI; gender not significant (LR p = 0.63 / 0.40) and removed; harsh braking ×1.21-1.35 after removing up to two crash-recorded brakes per claim | ✅ | Rating factor table, notebooks 05, 12 |
| 4 | Lift over the current tariff | Gini 0.27 → 0.55 out-of-fold, +0.28 (CI 0.25-0.31), with kilometres measured in the period (pay-per-km); 0.22 → 0.29 with information known upfront | ✅ | Notebooks 04, 12 |
| 5 | Calibration by decile | Observed / expected 0.87-1.22 in every decile | ✅ | Notebook 06 |
| 6 | Double lift against the current tariff | Champion tracks observed frequency (0.07-3.01 vs observed 0.08-2.67); current tariff flat | ✅ | Notebook 06 |
| 7 | One-way actual vs expected by factor | 1.00 on all categorical factors; 0.86-1.22 on harsh braking, 0.79-1.11 on mileage | ⚠️ | Notebook 07: band or spline these factors in the next version |
| 8 | Challenger model | LightGBM +0.022 Gini (CI 0.011-0.033); GLM retained for transparency | ✅ | Notebook 06 |
| 9 | Severity and pure premium | Gamma deviance 1.398 → 1.349; pure-premium Gini 0.43 → 0.56 | ✅ | Notebook 06 |
| 10 | External benchmark on real claims | freMTPL2 (678,013 real policies): GLM Gini 0.29, calibration 0.92-1.04; challenger lead +0.057 under grouped and +0.061 under random split | ✅ | Notebook 09 |
| 11 | Customer dislocation and off-balance | 93 % of premiums move > 10 %; with a ±25 % cap 83 % are capped, off-balance ×1.61 | ⚠️ | Notebook 07: phase in over several renewals |
| 12 | Regulatory and fairness review | Gender and credit score excluded; champion within 0.7 % of the discrimination-free premium for 95 % of policies (notebook 10); region kept as a classical factor | ⚠️ | Review location factors and UU PDP consent before filing |
| 13 | Transfer to the target market | Quito event rates 26-36 vs portfolio median 3.7 harsh brakes per 1,000 km | ❌ | Notebook 02: recalibrate thresholds and refit on local claims |

## Fairness and governance

- **Gender** is excluded: not significant (LR test p = 0.63 traditional, 0.40 telematics) and removing it costs nothing.
- **Credit score** is excluded: generally not available to Indonesian motor insurers.
- **Area** (urban / rural) stays as a classical factor; the finer territory code is used only by the challenger. Review
  location-based factors for indirect discrimination.
- Telematics data is personal data under **UU No. 27/2022 (PDP)**: explicit consent, purpose limitation, data
  minimisation and the right to withdraw.
- Every factor is a published relativity with a confidence interval, so the tariff can be reviewed by a pricing
  committee and the regulator.

## Limitations

- Synthetic and Canadian claims: relative effects transfer more safely than levels. Motorcycles, Indonesian traffic and
  repair costs are not represented.
- Harsh-event rates depend on traffic and device: Quito drivers record 26-36 harsh brakes per 1,000 km vs a portfolio
  median of 3.7. Thresholds or relativities must be recalibrated on local data.
- Telematics and claims are from the same period; a production tariff must use prior-period driving.
- A driver's event rate needs about 15,000 km to be known within ±25 % at typical rates; blend with the portfolio rate
  until then.
- The OJK band (3.82-4.20 %) is one published example; verify the category and *wilayah* before use.

## Maintenance

- `pytest` (23 tests): metrics, GLM recovery of a known effect, tariff card equals the GLM, balance property, champion
  has no gender or credit score, rating table, off-balance and capped dislocation, harsh-event detection, credibility, the real-claims
  benchmark pipeline (grouping, GLM recovery, balanced challenger).
- CI: `.github/workflows/telematics-motor-pricing-tests.yml`.
- Re-run the study with `python -m src.train` (about 4 minutes). Refit and repeat the one-way and dislocation checks
  whenever new claims or a new device / app arrive.
