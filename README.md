# Credit Risk for Consumer Lending

### Turning risk models into credit policy and profit.

Credit risk is the core of this portfolio: PD, LGD and EAD models carried through to cut-offs, limits, pricing and
the profit and loss of a lending book. The other projects apply the same approach to other risks and problems with
machine learning and AI.

| Cost of Credit | WO / ANR |
|:---:|:---:|
| **11.00 % → 8.24 %** | **8.80 % → 6.10 %** |

Professional result of the loss-modelling framework reconstructed in [part 1](credit-risk/loss-modeling-and-profitability/).

## Portfolio

| Part | What it covers | Methods | Status |
|---|---|---|---|
| **1 · [Credit risk](#1--credit-risk)** | PD, LGD, EAD → cut-off → limit and pricing → profit | Statistics, machine learning | Done |
| **2 · Portfolio risk** | Vintage and roll-rate analysis, stress testing, expected credit loss under PSAK 109, risk appetite, a report to the risk committee; collection strategy as an option | Stress testing, reinforcement learning | In progress |
| **3 · AI in the credit process** | A credit-memo assistant that cites the credit policy; forged-document detection as an option. The analyst still decides | LLM, NLP, image processing | Planned |
| **4 · AI governance** | Validating the credit model (fairness, explainability, drift), the LLM (numbers, citations, prompt injection, privacy) and the document check (genuine documents flagged, forgeries missed), ending in a fit-for-use decision | Model validation | Planned |
| **5 · [Insurance risk](#5--insurance-risk)** | Telematics motor pricing | GLM, machine learning | Done |
| **6 · [Applied machine learning](#6--applied-machine-learning)** | Predictive maintenance, cloud cost, mobility, sensor data | Classification, forecasting, clustering, routing | Done |

## 1 · Credit risk

[**Credit Risk Loss Modeling & Profitability Optimization**](credit-risk/loss-modeling-and-profitability/): how PD,
LGD and EAD models become credit-policy decisions (approval cut-off, write-off, cost of credit) and, in the end,
portfolio profit. Built on 30,000 real credit card accounts (PD scorecard, Gini 0.48 on unseen accounts; EAD of a
credit line) and 262,991 completed Lending Club loans (LGD, pricing, cut-off, profit). A cut-off chosen on 2013 loans
turns the 2014 book from −0.05 % to +0.35 % ROA, by declining the *safest* grade, whose price did not cover its cost.
Includes a one-file cut-off and pricing simulator.

## 5 · Insurance risk

[**Telematics Motor Insurance Pricing for Indonesia**](insurance-risk/telematics-motor-pricing/): driving data lifts the
ranking of claim risk (Gini) from 0.27 to 0.55 with pay-per-km pricing. Inside the OJK tariff band the premium can move
only ±3.8 % on average, so the value comes from retaining safe customers, coaching risky drivers and renewal review. Poisson
GLM as the filed tariff, machine learning as the challenger, a 13-point model card.

## 6 · Applied machine learning

| Project | Question | Result |
|---|---|---|
| [Predictive maintenance](applied-ml/predictive-maintenance/) | Which machines will fail before the next shift? | 61 of 68 failures caught (PR-AUC 0.905); maintenance cost −72 % under illustrative costs |
| [Cloud cost forecasting](applied-ml/cloud-cost-forecasting/) | What will cloud spend be next week, and when is a spike an incident? | 1-day error 3.0 % vs 6.9 % for the naive forecast; 12 of 12 cost incidents caught |
| [Where should a ride-hailing driver wait?](applied-ml/mobility/ride-hailing-driver-positioning/) | Wait here or ride one area over? | +51 % requests for one driver; about +1.4 % for the fleet once drivers are spread out (simulation) |
| [How far is your walk to the bus or train?](applied-ml/mobility/jakarta-walk-to-transit/) | How far do Jakartans really walk to Transjakarta, KRL, MRT and LRT? | 19 % live within 10 minutes of a BRT or rail station on foot; interactive map |
| [SensorLens](applied-ml/sensorlens/) | How many of 128 sensor signals are needed, and for how long? | 8 dimensions are enough at calibration; drift, not dimensionality, is the bottleneck |

The two mobility projects fit together: the Jakarta map shows where the first kilometre to a station is missing, and
the driver-positioning model shows where a ride-hailing driver should wait for those trips.

Method notes written alongside these projects: [supervised learning](applied-ml/playbooks/supervised-learning.md) ·
[classification](applied-ml/playbooks/classification.md) · [regression](applied-ml/playbooks/regression.md) ·
[unsupervised learning](applied-ml/playbooks/unsupervised-learning.md) · [clustering](applied-ml/playbooks/clustering.md) ·
[dimensionality reduction](applied-ml/playbooks/dimensionality-reduction.md)

## Repository layout

```
├── credit-risk/
│   └── loss-modeling-and-profitability/    1 · PD, LGD, EAD → credit policy → profit
├── insurance-risk/
│   └── telematics-motor-pricing/           5 · GLM tariff with driving data
└── applied-ml/
    ├── predictive-maintenance/
    ├── cloud-cost-forecasting/
    ├── mobility/
    │   ├── ride-hailing-driver-positioning/
    │   └── jakarta-walk-to-transit/
    ├── sensorlens/
    └── playbooks/                          method notes
```

Each project with code has its own tests, run in CI on every change.
