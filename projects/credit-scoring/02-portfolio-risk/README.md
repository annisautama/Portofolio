# 02 · Portfolio Risk: Vintages, PSAK 109 ECL, Stress Tests and the Risk Committee

[![Tests](https://github.com/annisautama/Portofolio/actions/workflows/credit-risk-tests.yml/badge.svg)](https://github.com/annisautama/Portofolio/actions/workflows/credit-risk-tests.yml)

**What a Chief Risk Officer needs every quarter:** is the book getting worse, is the allowance enough, what happens in
a downturn, and are we inside appetite. Built on the same real loans as [part 01](../01-credit-risk-models/), with
the [collection strategy](collection-strategy/) for accounts that fall behind.

**The output is a report, not a notebook:** [reports/risk_committee_report.md](reports/risk_committee_report.md), a
one-page paper for the risk committee written from the computed numbers, with the decisions it asks for.

📊 **Business briefing:** [slides (PDF)](reports/deck.pdf) · [PowerPoint (.pptx)](reports/deck.pptx)

## Key results

| Question | Answer |
|---|---|
| Is the book getting worse? | Yes. Loans issued in 2014 default more than those issued in 2013: 13.7 % against 12.3 % over their life, and the gap shows from the first year (4.1 % against 3.8 % after 12 months on book). |
| Is the PSAK 109 allowance enough? | No. On 30 June 2015 the allowance for the 2014 book, probability-weighted over three scenarios as PSAK 109 requires, was US$ 80.9 M; the loss that followed over the same horizon was US$ 85.2 M, **5.3 % more** (US$ 4.3 M). Calibrated on its own period, the same method holds 5 % more than the loss that followed. |
| What does a downturn cost? | Against the booked allowance, PD x 1.5 adds 30 %; PD x 2 with LGD + 5 pp adds 70 %, taking Cost of Credit from 5.1 % to 9.1 % and ROA to −4.0 %. |
| Are we inside appetite? | Cost of Credit, write-offs, stage 2 and 3 and concentration are green; **ROA after credit loss and costs is red** (−0.05 % against a 0 % limit). |
| What goes to the committee? | A management overlay of US$ 4.3 M (5.3 % of the weighted allowance) until PD is recalibrated on 2014 loans, the recalibration itself, and repricing grade A by +0.73 pp (part 01), the one grade short of its cost on 2013 loans, which lifts ROA to +0.13 % with write-offs and Cost of Credit still green. Grade E also fell short on the 2014 book (0.36 pp) and goes on watch. Declining grade A instead would breach the 7.0 % WO / ANR limit. |

<img src="outputs/figures/01_vintage_curves.png" width="640" />

## Methods

**Vintage analysis.** Cumulative default rate by months on book for each monthly vintage (24 cohorts, 262,991
loans). The default month is the first missed payment, the month after the last one.

**Roll rates.** Monthly transitions between delinquency buckets (current, 1-2, 3-5, 6+ months late) from six
monthly statements of 30,000 credit card accounts. Each month 6.1 % of current accounts fall behind; from 3-5 months
late, 6.9 % reach write-off within a year against 0.5 % from current.

<img src="outputs/figures/02_roll_rates.png" width="470" />

**Expected credit loss under PSAK 109** (the Indonesian standard aligned with IFRS 9).

```
Stage 1  performing             12-month ECL
Stage 2  30-89 days past due    lifetime ECL   (significant increase in credit risk)
Stage 3  90+ days past due      lifetime ECL   (credit-impaired)

ECL = Σ_t  P(default in month t) × scheduled balance in month t × LGD × discount at the loan rate
```

- Monthly default hazards by grade and months on book, and LGD by grade, come from the 2013 loans. They are applied
  to the book of 2014 loans on 30 June 2015: 138,785 loans, US$ 1,289 M.
- Forward-looking scenarios: upside, base and downside with weights 20/60/20 % and PD multipliers 0.85/1.0/1.4. The
  probability-weighted ECL, US$ 80.9 M, is the allowance booked, backtested and stressed. The stage table below is
  the base scenario (US$ 79.1 M).
- Backtest: because every loan has run to the end, the booked allowance can be compared with the loss that actually
  followed.

| Stage | Balance | ECL | Coverage |
|---|---:|---:|---:|
| 1 | US$ 1,261.5 M | US$ 55.0 M | 4.4 % |
| 2 | US$ 14.4 M | US$ 12.5 M | 87.1 % |
| 3 | US$ 13.3 M | US$ 11.5 M | 87.1 % |

<img src="outputs/figures/03_ecl_backtest_stress.png" />

**Stress test.** PD and LGD shocks on the reporting-date book; stressed lifetime loss carried into Cost of Credit
and ROA ([table](outputs/tables/stress_test.csv)).

**Risk appetite.** Seven metrics against an early-warning trigger (amber) and a limit (red)
([table](outputs/tables/risk_appetite.csv)).

## Limits of the data

- The file keeps only each loan's last payment, so a loan that fell behind and then caught up looks performing. Stage
  2 therefore holds only loans that never cured: its share is understated and its PD is 100 %.
- Scenario weights and multipliers, stress shocks and appetite limits are assumptions for illustration, set in
  [portfolio/config.py](portfolio/config.py).
- In production the hazards would come from vintages observed up to the reporting date; here the finished 2013
  vintages stand in for that history.

## Notebooks

Each notebook runs on the project's own package and shows every step with its output. Run them from the `notebooks/` folder after installing `requirements.txt` and Jupyter.

| Notebook | Question |
|---|---|
| [01_vintage_and_roll_rates](notebooks/01_vintage_and_roll_rates.ipynb) | Is the book getting worse? Vintage curves and monthly roll rates |
| [02_ecl_psak109](notebooks/02_ecl_psak109.ipynb) | Staging, the PSAK 109 allowance, scenarios, and a back-test against the loss that followed |
| [03_stress_appetite_committee](notebooks/03_stress_appetite_committee.ipynb) | Stress tests, the risk appetite dashboard and the report to the risk committee |

## Reproduce

```bash
pip install -r requirements.txt pytest
python scripts/run_all.py
pytest -q
```

Data: Lending Club 36-month loans 2013-2014 (OpenML 43502, CC BY-SA 4.0) and UCI Default of Credit Card Clients
(Yeh & Lien, 2009, CC BY 4.0), in [../data](../data/). Portfolio case study, not affiliated with Lending Club.
