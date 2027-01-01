# What Changes in Indonesia

The models in parts 01–04 are built on public data from Taiwan (credit cards) and the United States (Lending Club
loans), because no Indonesian loan book of that size is public. The methods carry over; the inputs, definitions and
rules do not. This page lists what a lender in Indonesia would change, part by part.

*Regulation changes: the rules named here are the ones in force when this page was written. Check the current text
before relying on it.*

## 1. Credit bureau data: SLIK

**SLIK** (Sistem Layanan Informasi Keuangan) is the credit bureau run by OJK since 2018, replacing Bank Indonesia's
SID. Banks and multifinance companies report every credit facility to it each month: the lender, the limit, the
balance, days past due and the collectability grade. POJK 11 of 2024 (amending POJK 18/POJK.03/2017) widened the
reporters: P2P lending platforms (LPBBTI, now called *pindar*) had to become SLIK reporters by 31 July 2025, so
online loans now show up in SLIK too. Private credit bureaus (LPIP, such as Pefindo Biro Kredit and CLIK) add scores
and data from lenders outside SLIK.

| In this portfolio | In Indonesia |
|---|---|
| Six monthly statements from one card issuer (Taiwan) | Up to 24 months of history across every lender in SLIK, P2P platforms included |
| Features: repayment status, utilisation, bill and payment amounts | Add: worst collectability in 12 months, number of active lenders, total exposure across lenders, new facilities in the last 6 months, restructured facilities |
| Lending Club grade as the price bucket | The lender's own score bands, built on SLIK and application data |

SLIK shows what a borrower owes **elsewhere**, which the Taiwanese data cannot. For PD, the number of lenders and the
worst collectability across them are usually among the strongest characteristics, so the scorecard of part 01 would
be rebuilt, not just recalibrated.

## 2. Default and staging: collectability (kolektibilitas)

OJK grades every credit facility into five collectability grades (for commercial banks, POJK 40/POJK.03/2019 on asset
quality):

| Kolektibilitas | Name | Days past due | PSAK 109 stage (usual mapping) |
|---|---|---|---|
| 1 | Lancar (current) | 0 | Stage 1 |
| 2 | Dalam Perhatian Khusus (special mention) | 1–90 | Stage 2 from 30 days past due |
| 3 | Kurang Lancar (substandard) | 91–120 | Stage 3 |
| 4 | Diragukan (doubtful) | 121–180 | Stage 3 |
| 5 | Macet (loss) | over 180 | Stage 3 |

What changes in this portfolio:

- **Default definition.** Part 01 uses "charged off" (Lending Club) and "missed the next payment" (Taiwan). In
  Indonesia the usual default is collectability 3 or worse (90+ days past due), the NPL definition.
- **Staging.** Part 02 stages on 30 and 90 days past due, which maps onto collectability 2 and 3. A restructured
  loan stays in stage 2 or 3 for a probation period under the lender's policy, whatever its current days past due.
- **Write-off.** Lenders usually write off from collectability 5 with full provision (hapus buku), and keep collecting
  afterwards. Recoveries after write-off feed LGD as in part 01.
- **Accounting name.** PSAK 109 is the current number of the standard formerly called PSAK 71 (IFRS 9). Part 02's
  method applies unchanged: 12-month ECL in stage 1, lifetime ECL in stages 2 and 3, probability-weighted scenarios.

## 3. OJK rules that shape the models

| Area | What it changes |
|---|---|
| **Consumer protection** (POJK 22 of 2023) | Collection conduct is regulated: no threats or abuse, identified collectors, contact limited to reasonable hours. Part 02's collection strategy chooses *whom* to contact and *when*; in Indonesia the actions it may choose from are narrower, and a complaint is a cost in the reward |
| **P2P lending** (POJK 40 of 2024, in force since 27 December 2024, which replaced POJK 10/POJK.05/2022; operations in SEOJK 19/SEOJK.06/2025) | A cap on the total economic benefit (interest and fees) a platform may charge per day. Part 01's repricing has a ceiling: a grade whose break-even price is above the cap can only be declined. Since July 2025 P2P loans are also in SLIK, so a borrower's online debt counts in the PD features of section 1 |
| **Personal data** (Law 27 of 2022, UU PDP) | Consent, purpose limits and the right to an explanation. Part 03's memo assistant already keeps protected characteristics out of the drafter and gives reason codes; in Indonesia religion and ethnicity join sex, age and marital status in the fairness tests of part 04 |
| **Model risk** | Banks apply OJK risk management rules, with validation by a function separate from model development. Part 04 is a validation exercise; in a bank it is done by that separate team |

## 4. Seasonality: Lebaran

Idul Fitri moves about 11 days earlier every year, because it follows the Islamic calendar. A model with calendar-month
seasonality puts the Lebaran effect in the wrong month most years.

- **Before Lebaran:** demand for cash and consumer loans rises (travel home, gifts, new clothes). Employers must pay
  the religious holiday allowance (THR) at least 7 days before the holiday, so repayments often improve just before it.
- **Around the holiday:** many borrowers and collectors travel home (mudik); branches and field collection slow
  down, so early delinquency rises for a few weeks and then partly cures.
- **After Lebaran:** loans taken for the holiday start to fall due with no THR behind them; first-payment default
  on pre-Lebaran vintages is the signal to watch.

What changes in this portfolio:

- **Vintages and roll rates (part 02):** compare a vintage with the one from the same position relative to Lebaran,
  not the same calendar month, and read roll rates in the Lebaran month as partly seasonal.
- **PD and ECL:** add a "weeks to or from Lebaran" feature for behavioural models, and do not let a seasonal spike
  in 30 days past due move accounts to stage 2 without a check on cures.
- **Collection (part 02):** plan capacity around the holiday, and put early-bucket contact before the mudik period.
- Other Indonesian seasons follow the same logic: the school year start (July) and year-end.

## 5. Money and cost

- Amounts in rupiah, and the cost of funds from the lender's own funding (deposit rates follow the BI rate). Part 01
  assumes 4 % cost of funds and 3 % operating cost; an Indonesian consumer lender's figures are usually higher, which
  moves every break-even price.
- Risk appetite limits (part 02) are set by the lender's board; the levels used here are illustrative.

## What carries over unchanged

The structure: PD × LGD × EAD, a policy chosen on one period and tested on the next, risk appetite with triggers and
limits, a probability-weighted allowance backtested against the loss that followed, stress tests, and a validation
that can say no. Those are the parts of this portfolio meant to transfer.
