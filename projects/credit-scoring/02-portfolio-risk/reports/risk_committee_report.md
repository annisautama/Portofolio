# Consumer Loan Book: Report to the Risk Committee

Reporting date **2015-06-30** · book: 36-month consumer loans issued in 2014 · prepared by Credit Risk. *Portfolio case study on public Lending Club data; appetite limits and scenario weights are illustrative.*

## 1. Summary

- **Risk is rising by vintage.** Loans issued in 2014 default more than those issued in 2013 (13.7 % against 12.3 % over their life); after 12 months on book the gap is already visible.
- **The allowance is short.** The PSAK 109 allowance of US$ 79.1 M was followed by US$ 85.2 M of loss over the same horizon (7.7 % more). The model is calibrated on 2013 loans and does not see the deterioration.
- **Appetite:** 1 metric(s) red, 0 amber, 6 green.
- **Stress:** in the severe scenario (PD x 2, LGD + 5 pp) the allowance rises to US$ 137.8 M (+74 %) and ROA falls to -4.00 %.

## 2. Decisions requested

1. Approve a management overlay of 8 % on the stage 1 and 2 allowance until the PD model is recalibrated on 2014 loans.
2. Approve the recalibration of the 12-month and lifetime PD with the most recent vintages, for validation before the next quarter.
3. Agree remediation for the red metrics: ROA after credit loss and costs. Credit Risk proposes to reprice or tighten the cut-off on the grades whose return does not cover credit loss and cost (see part 01).

## 3. Risk appetite

| Metric | Value | Trigger | Limit | Status |
|---|---:|---:|---:|---|
| Cost of Credit (annual) | 5.11 % | 5.5 % | 6.5 % | 🟢 Green: within appetite |
| WO / ANR (annual) | 5.87 % | 6.0 % | 7.0 % | 🟢 Green: within appetite |
| Stage 2 share of balance | 1.11 % | 3.0 % | 5.0 % | 🟢 Green: within appetite |
| Stage 3 share of balance | 1.03 % | 1.5 % | 2.5 % | 🟢 Green: within appetite |
| ECL coverage of balance | 6.28 % | 5.0 % | 4.0 % | 🟢 Green: within appetite |
| Balance in grades D-G | 16.26 % | 20.0 % | 25.0 % | 🟢 Green: within appetite |
| ROA after credit loss and costs | -0.05 % | 1.0 % | 0.0 % | 🔴 Red: limit breached |

## 4. Expected credit loss (PSAK 109)

Book: 138,785 loans, balance US$ 1,289.1 M.

| Stage | Loans | Balance | ECL | Coverage |
|---|---:|---:|---:|---:|
| 1 · performing (12-month ECL) | 135,931 | US$ 1,261.5 M | US$ 55.0 M | 4.4 % |
| 2 · 30-89 days past due (lifetime) | 1,554 | US$ 14.4 M | US$ 12.5 M | 87.1 % |
| 3 · 90+ days past due (lifetime) | 1,300 | US$ 13.3 M | US$ 11.5 M | 87.1 % |

Forward-looking scenarios (weight, PD multiplier): upside 20 % x0.85, base 60 % x1.0, downside 20 % x1.4. Probability-weighted ECL: **US$ 80.9 M**.

## 5. Stress test

| Scenario | ECL | Change | Cost of Credit | ROA |
|---|---:|---:|---:|---:|
| Base | US$ 79.1 M | +0 % | 5.11 % | -0.05 % |
| PD x 1.5 | US$ 105.1 M | +33 % | 6.89 % | -1.83 % |
| LGD + 5 pp | US$ 83.6 M | +6 % | 5.40 % | -0.35 % |
| Severe: PD x 2, LGD + 5 pp | US$ 137.8 M | +74 % | 9.06 % | -4.00 % |

## 6. Early warning from the card book

Roll rates on credit card accounts: 6.1 % of current accounts fall 1-2 months behind each month; from 3-5 months late, 6.9 % reach write-off within 12 months against 0.5 % from current. Collection effort is worth most in the early buckets (see the collection strategy).

## 7. Method and limits

- PD: monthly default hazards by grade and months on book from 2013 loans; delinquent loans use the share that went on to charge-off. LGD by grade from recoveries on 2013 loans. EAD: scheduled balance.
- The data keeps only each loan's last payment, so a loan that fell behind and caught up looks performing: stage 2 holds only loans that never cured, and the stage 2 share is understated.
- Scenario weights, multipliers and appetite limits are assumptions for illustration.
