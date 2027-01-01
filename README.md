# Credit Risk for Consumer Lending

**Annisa Utama Berliana** | Senior Data Scientist, Credit Scoring | [GitHub](https://github.com/annisautama)

Moving from building credit models to owning credit policy and portfolio results.

### Turning risk models into credit policy and profit.

Credit risk is the core of this portfolio: PD, LGD and EAD models carried through to cut-offs, limits, pricing, the
allowance, risk appetite and the profit and loss of a lending book. The other projects apply the same approach to
other risks and problems with machine learning and AI.

| Cost of Credit | WO / ANR |
|:---:|:---:|
| **11.00 % → 8.24 %** | **8.80 % → 6.10 %** |

Professional result of the loss-modelling framework reconstructed in [part 1](projects/credit-scoring/01-credit-risk-models/).

## Start here

Three documents, ten minutes:

1. **[Report to the risk committee](projects/credit-scoring/02-portfolio-risk/reports/risk_committee_report.md)**:
   one page on the 2014 loan book: appetite, a PSAK 109 allowance 5.3 % short of the loss that followed, stress, and
   the decisions asked for.
2. **[Validation decision](projects/credit-scoring/04-ai-governance/reports/validation_report.md)**: fit for use,
   fit with conditions or not yet, for the scorecard, the memo assistant and the document detector.
3. **[Cut-off and pricing simulator](projects/credit-scoring/01-credit-risk-models/app/pricing_cutoff_simulator.html)**:
   approve and price each grade on 263,000 real loans and watch write-offs move against risk appetite. One offline
   file: download it and open it in a browser.

The data is from Taiwan and the United States. **[What changes in Indonesia](projects/credit-scoring/indonesia-context.md)**:
SLIK, OJK rules, collectability, and Lebaran.

## Portfolio

| Part | Scope | Techniques | Status |
|---|---|---|---|
| **1. [Credit risk](projects/credit-scoring/01-credit-risk-models/) (core)** | PD / LGD / EAD → cut-off → limit and pricing → profit | Statistics, ML | Done |
| **2. [Portfolio risk](projects/credit-scoring/02-portfolio-risk/)** | Vintage, roll rate, stress testing, ECL under PSAK 109, risk appetite, a report to the risk committee, collection strategy | Stress testing, RL | Done |
| **3. [AI in the credit process](projects/credit-scoring/03-ai-credit-process/)** | 3a. Credit memo assistant that cites the credit policy. 3b. Forged-document detection. The analyst still decides | LLM / NLP, image processing | Done; a local open-weight LLM tested on 30 memos |
| **4. [AI governance](projects/credit-scoring/04-ai-governance/)** | A validation exercise on the credit model (fairness, explainability, drift), the memo assistant (numbers, citations, prompt injection, privacy) and document detection, ending in a fit-for-use decision | Model validation | Done; the chat-model drafter awaits its LLM evaluation |
| **5. [Other risks](#5-other-risks)** | Telematics pricing | GLM, ML | Done |
| **6. [Other applied ML](#6-other-applied-ml)** | Predictive maintenance, cloud cost, urban mobility, SensorLens | Classification, forecasting, clustering | Done |

Every project has a business briefing deck (PDF and PowerPoint), linked at the top of its README.

## See it in motion

| Would you lend? | Jakarta, minute by minute | A weekday in New York |
|:---:|:---:|:---:|
| <a href="projects/credit-scoring/01-credit-risk-models/#-would-you-lend-a-game-on-real-loans"><img src="projects/credit-scoring/01-credit-risk-models/outputs/figures/06_would_you_lend.gif" width="260"></a> | <a href="projects/other-applied-ml/mobility/jakarta-walk-to-transit/#minute-by-minute"><img src="projects/other-applied-ml/mobility/jakarta-walk-to-transit/outputs/figures/05_city_lights_up.gif" width="260"></a> | <a href="projects/other-applied-ml/mobility/ride-hailing-driver-positioning/"><img src="projects/other-applied-ml/mobility/ride-hailing-driver-positioning/outputs/figures/36_a_day_in_new_york.gif" width="260"></a> |
| A game on 12 real 2014 loans: lend or decline, then see what happened. The safest grade lost money | Streets light up as the walk from a BRT or rail station gets longer: 19 % of residents within 10 minutes | Hour by hour, where ride-hailing drivers go missing: homes at dawn, airports at midnight |

## 1. Credit risk (core)

Parts 1–4 live together in [projects/credit-scoring](projects/credit-scoring/) and share one data folder.

| Part | Key result |
|---|---|
| [1. Credit risk models](projects/credit-scoring/01-credit-risk-models/) | A PD scorecard with Gini 0.48 on unseen accounts, LGD ≈ 87 %, EAD of loans and credit lines. The policy chosen on 2013 loans, **reprice the safest grade (A) by +0.73 pp**, turns the 2014 book from −0.05 % to +0.13 % ROA with write-offs and Cost of Credit inside appetite. Declining grade A would earn more but breach the 7.0 % WO / ANR limit |
| [2. Portfolio risk](projects/credit-scoring/02-portfolio-risk/) | The probability-weighted PSAK 109 allowance (US$ 80.9 M) fell 5.3 % short of the loss that followed, because risk rose inside each grade: a US$ 4.3 M overlay until recalibration. A severe stress adds 70 %. Collecting by bucket and balance, learned with reinforcement learning, costs 16 % less than no contact |
| [3. AI in the credit process](projects/credit-scoring/03-ai-credit-process/) | A credit memo assistant whose numbers come from the scorecard and whose recommendations cite the policy: 400 of 400 template-drafted memos pass eight checks, every prompt-injection note is flagged. A local open-weight LLM (Qwen2.5 3B) drafting the same memos passed only 2 of 30, and the checks stopped the other 28 before an analyst saw them. A document detector catches most retyped amounts at 1.7 % false alarms, and misses copied ones |
| [4. AI governance](projects/credit-scoring/04-ai-governance/) | Fairness, explainability, drift and red-team tests end in a [fit-for-use decision](projects/credit-scoring/04-ai-governance/reports/validation_report.md): three tools fit with conditions; the chat-model drafter, run on a local 3B model, is not fit for use (2 of 30 memos pass). Built and validated by the same person here; in a bank a separate team validates |

## 5. Other risks

[**Telematics Motor Insurance Pricing for Indonesia**](projects/other-risks/telematics-motor-pricing/): driving data lifts the
ranking of claim risk (Gini) from 0.27 to 0.55 with pay-per-km pricing. Inside the OJK tariff band the premium can move
only ±3.8 % on average, so the value comes from retaining safe customers, coaching risky drivers and renewal review.

## 6. Other applied ML

| Project | Question | Result |
|---|---|---|
| [Predictive maintenance](projects/other-applied-ml/predictive-maintenance/) | Which machines will fail before the next shift? | 61 of 68 failures caught (PR-AUC 0.905); maintenance cost −72 % under illustrative costs |
| [Cloud cost forecasting](projects/other-applied-ml/cloud-cost-forecasting/) | What will cloud spend be next week, and when is a spike an incident? | 1-day error 3.0 % vs 6.9 % for the naive forecast; 12 of 12 cost incidents caught |
| [Where should a ride-hailing driver wait?](projects/other-applied-ml/mobility/ride-hailing-driver-positioning/) | Wait here or ride one area over? | +51 % requests for one driver; about +1.4 % for the fleet once drivers are spread out (simulation) |
| [How far is your walk to the bus or train?](projects/other-applied-ml/mobility/jakarta-walk-to-transit/) | How far do Jakartans really walk to Transjakarta, KRL, MRT and LRT? | 19 % live within 10 minutes of a BRT or rail station on foot; interactive map |
| [SensorLens](projects/other-applied-ml/sensorlens/) | How many of 128 sensor signals are needed, and for how long? | 8 dimensions are enough at calibration; drift, not dimensionality, is the bottleneck |
