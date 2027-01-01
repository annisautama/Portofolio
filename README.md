# Credit Risk for Consumer Lending

### Turning risk models into credit policy and profit.

Credit risk is the core of this portfolio: PD, LGD and EAD models carried through to cut-offs, limits, pricing and
the profit and loss of a lending book. The other projects apply the same approach to other risks and problems with
machine learning and AI.

| Cost of Credit | WO / ANR |
|:---:|:---:|
| **11.00 % → 8.24 %** | **8.80 % → 6.10 %** |

Professional result of the loss-modelling framework reconstructed in [part 1](projects/credit-scoring/01-credit-risk-models/).

## Portfolio

| Part | Scope | Techniques | Status |
|---|---|---|---|
| **1. [Credit risk](projects/credit-scoring/01-credit-risk-models/) (core)** | PD / LGD / EAD → cut-off → limit and pricing → profit | Statistics, ML | Done |
| **2. [Portfolio risk](projects/credit-scoring/02-portfolio-risk/)** | Vintage, roll rate, stress testing, ECL under PSAK 109, risk appetite, a report to the risk committee, collection strategy | Stress testing, RL | Done |
| **3. [AI in the credit process](projects/credit-scoring/03-ai-credit-process/)** | 3a. Credit memo assistant that cites the credit policy. 3b. Forged-document detection. The analyst still decides | LLM / NLP, image processing | Done |
| **4. [AI governance](projects/credit-scoring/04-ai-governance/)** | Validation of the credit model (fairness, explainability, drift), the LLM (accuracy of numbers, citations, prompt injection, privacy) and document detection (genuine documents wrongly flagged, forgeries that get through), ending in a fit-for-use decision | Model validation | Done |
| **5. [Other risks](#5-other-risks)** | Telematics pricing | GLM, ML | Done |
| **6. [Other applied ML](#6-other-applied-ml)** | Predictive maintenance, cloud cost, urban mobility, SensorLens | Classification, forecasting, clustering | Done |

## Business briefings

Every project has a briefing deck for a management audience, in one format: the problem, the evidence, the value, the plan, and what is proven against what still needs the company's own data.

[Credit risk models](projects/credit-scoring/01-credit-risk-models/reports/deck.pdf) ([.pptx](projects/credit-scoring/01-credit-risk-models/reports/deck.pptx)) · [Portfolio risk](projects/credit-scoring/02-portfolio-risk/reports/deck.pdf) ([.pptx](projects/credit-scoring/02-portfolio-risk/reports/deck.pptx)) · [AI in the credit process](projects/credit-scoring/03-ai-credit-process/reports/deck.pdf) ([.pptx](projects/credit-scoring/03-ai-credit-process/reports/deck.pptx)) · [AI governance](projects/credit-scoring/04-ai-governance/reports/deck.pdf) ([.pptx](projects/credit-scoring/04-ai-governance/reports/deck.pptx)) · [Telematics pricing](projects/other-risks/telematics-motor-pricing/reports/deck.pdf) ([.pptx](projects/other-risks/telematics-motor-pricing/reports/deck.pptx)) · [Predictive maintenance](projects/other-applied-ml/predictive-maintenance/reports/deck.pdf) ([.pptx](projects/other-applied-ml/predictive-maintenance/reports/deck.pptx)) · [Cloud cost forecasting](projects/other-applied-ml/cloud-cost-forecasting/reports/deck.pdf) ([.pptx](projects/other-applied-ml/cloud-cost-forecasting/reports/deck.pptx)) · [Ride-hailing driver positioning](projects/other-applied-ml/mobility/ride-hailing-driver-positioning/reports/deck.pdf) ([.pptx](projects/other-applied-ml/mobility/ride-hailing-driver-positioning/reports/deck.pptx)) · [Jakarta walk to transit](projects/other-applied-ml/mobility/jakarta-walk-to-transit/reports/deck.pdf) ([.pptx](projects/other-applied-ml/mobility/jakarta-walk-to-transit/reports/deck.pptx)) · [SensorLens](projects/other-applied-ml/sensorlens/reports/deck.pdf) ([.pptx](projects/other-applied-ml/sensorlens/reports/deck.pptx))

The decks are built from one template in [tools/decks](tools/decks/).

## See it in motion

| Would you lend? | Jakarta, minute by minute | A weekday in New York |
|:---:|:---:|:---:|
| <a href="projects/credit-scoring/01-credit-risk-models/#-would-you-lend-a-game-on-real-loans"><img src="projects/credit-scoring/01-credit-risk-models/outputs/figures/06_would_you_lend.gif" width="260"></a> | <a href="projects/other-applied-ml/mobility/jakarta-walk-to-transit/#minute-by-minute"><img src="projects/other-applied-ml/mobility/jakarta-walk-to-transit/outputs/figures/05_city_lights_up.gif" width="260"></a> | <a href="projects/other-applied-ml/mobility/ride-hailing-driver-positioning/"><img src="projects/other-applied-ml/mobility/ride-hailing-driver-positioning/outputs/figures/36_a_day_in_new_york.gif" width="260"></a> |
| A game on 12 real 2014 loans: lend or decline, then see what happened. The safest grade lost money | Streets light up as the walk from a BRT or rail station gets longer: 19 % of residents within 10 minutes | Hour by hour, where ride-hailing drivers go missing: homes at dawn, airports at midnight |

## 1. Credit risk (core)

Parts 1–4 live together in [projects/credit-scoring](projects/credit-scoring/) and share one data folder.

| Part | Key result |
|---|---|
| [1. Credit risk models](projects/credit-scoring/01-credit-risk-models/) | See below |
| [2. Portfolio risk](projects/credit-scoring/02-portfolio-risk/) | The PSAK 109 allowance fell 7.7 % short of the loss that followed, because risk rose inside each grade; a severe stress adds 74 %. A one-page [report to the risk committee](projects/credit-scoring/02-portfolio-risk/reports/risk_committee_report.md) asks for an overlay and a recalibration. Collecting by bucket and balance, learned with reinforcement learning, costs 16 % less than no contact |
| [3. AI in the credit process](projects/credit-scoring/03-ai-credit-process/) | A credit memo assistant whose numbers come from the scorecard and whose recommendations cite the policy: 400 of 400 memos pass eight checks, every prompt-injection note is flagged. A document detector catches most retyped amounts at 1.7 % false alarms, and misses copied ones |
| [4. AI governance](projects/credit-scoring/04-ai-governance/) | Fairness, explainability, drift and red-team tests end in a [fit-for-use decision](projects/credit-scoring/04-ai-governance/reports/validation_report.md): three tools fit with conditions, the chat-model drafter not fit until evaluated |

[**Credit Risk Loss Modeling & Profitability Optimization**](projects/credit-scoring/01-credit-risk-models/): how PD,
LGD and EAD models become credit-policy decisions (approval cut-off, write-off, cost of credit) and, in the end,
portfolio profit. Built on 30,000 real credit card accounts (PD scorecard, Gini 0.48 on unseen accounts; EAD of a
credit line) and 262,991 completed Lending Club loans (LGD, pricing, cut-off, profit). A cut-off chosen on 2013 loans
turns the 2014 book from −0.05 % to +0.35 % ROA, by declining the *safest* grade, whose price did not cover its cost.
Includes a one-file cut-off and pricing simulator.

## 5. Other risks

[**Telematics Motor Insurance Pricing for Indonesia**](projects/other-risks/telematics-motor-pricing/): driving data lifts the
ranking of claim risk (Gini) from 0.27 to 0.55 with pay-per-km pricing. Inside the OJK tariff band the premium can move
only ±3.8 % on average, so the value comes from retaining safe customers, coaching risky drivers and renewal review. Poisson
GLM as the filed tariff, machine learning as the challenger, a 13-point model card.

## 6. Other applied ML

| Project | Question | Result |
|---|---|---|
| [Predictive maintenance](projects/other-applied-ml/predictive-maintenance/) | Which machines will fail before the next shift? | 61 of 68 failures caught (PR-AUC 0.905); maintenance cost −72 % under illustrative costs |
| [Cloud cost forecasting](projects/other-applied-ml/cloud-cost-forecasting/) | What will cloud spend be next week, and when is a spike an incident? | 1-day error 3.0 % vs 6.9 % for the naive forecast; 12 of 12 cost incidents caught |
| [Where should a ride-hailing driver wait?](projects/other-applied-ml/mobility/ride-hailing-driver-positioning/) | Wait here or ride one area over? | +51 % requests for one driver; about +1.4 % for the fleet once drivers are spread out (simulation) |
| [How far is your walk to the bus or train?](projects/other-applied-ml/mobility/jakarta-walk-to-transit/) | How far do Jakartans really walk to Transjakarta, KRL, MRT and LRT? | 19 % live within 10 minutes of a BRT or rail station on foot; interactive map |
| [SensorLens](projects/other-applied-ml/sensorlens/) | How many of 128 sensor signals are needed, and for how long? | 8 dimensions are enough at calibration; drift, not dimensionality, is the bottleneck |

The two mobility projects fit together: the Jakarta map shows where the first kilometre to a station is missing, and
the driver-positioning model shows where a ride-hailing driver should wait for those trips.

Method notes written alongside these projects: [supervised learning](projects/other-applied-ml/playbooks/supervised-learning.md) ·
[classification](projects/other-applied-ml/playbooks/classification.md) · [regression](projects/other-applied-ml/playbooks/regression.md) ·
[unsupervised learning](projects/other-applied-ml/playbooks/unsupervised-learning.md) · [clustering](projects/other-applied-ml/playbooks/clustering.md) ·
[dimensionality reduction](projects/other-applied-ml/playbooks/dimensionality-reduction.md)

## Repository layout

```
projects/
├── credit-scoring/                         1–4 · the core
│   ├── README.md
│   ├── data/
│   ├── 01-credit-risk-models/              PD, LGD, EAD → credit policy → profit
│   ├── 02-portfolio-risk/
│   │   └── collection-strategy/            RL
│   ├── 03-ai-credit-process/
│   │   ├── credit-memo-assistant/          LLM
│   │   └── document-fraud/                 image processing
│   └── 04-ai-governance/
├── other-risks/                            5
│   └── telematics-motor-pricing/
└── other-applied-ml/                       6
    ├── predictive-maintenance/
    ├── cloud-cost-forecasting/
    ├── mobility/
    │   ├── ride-hailing-driver-positioning/
    │   └── jakarta-walk-to-transit/
    ├── sensorlens/
    └── playbooks/                          method notes
```

Each project with code has its own tests, run in CI on every change.
