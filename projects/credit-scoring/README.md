# Credit Scoring for Consumer Lending

**Turning risk models into credit policy and profit.** Four parts that follow a consumer loan book from the first
credit decision to the governance of the models and AI tools that make it.

| Part | Scope | Techniques | Status |
|---|---|---|---|
| **[01 · Credit risk models](01-credit-risk-models/)** | PD / LGD / EAD → cut-off → limit and pricing → profit | Statistics, ML | Done |
| **[02 · Portfolio risk](02-portfolio-risk/)** | Vintage, roll rate, stress testing, ECL under PSAK 109, risk appetite, a sample report to the risk committee. Optional: [collection strategy](02-portfolio-risk/collection-strategy/) | Stress testing, RL | Not started |
| **[03 · AI in the credit process](03-ai-credit-process/)** | [Credit memo assistant](03-ai-credit-process/credit-memo-assistant/) that cites the credit policy. Optional: [forged-document detection](03-ai-credit-process/document-fraud/). The analyst still decides | LLM / NLP, image processing | Not started |
| **[04 · AI governance](04-ai-governance/)** | Validation of the credit model, the LLM and document detection, ending in a fit-for-use decision | Model validation | Not started |

## 01 · Credit risk models: key results

- A PD scorecard on 30,000 real credit card accounts: Gini 0.48 on unseen accounts, calibrated, without sex, marital
  status, age or education.
- LGD ≈ 87 % and EAD from 262,991 completed Lending Club loans; EAD of a credit line 1.42 × the balance.
- A cut-off chosen on 2013 loans turns the 2014 book from −0.05 % to +0.35 % ROA by declining the *safest* grade,
  whose price did not cover its cost.
- A one-file cut-off and pricing simulator.

## Layout

```
credit-scoring/
├── README.md
├── data/                        shared raw data, with sources and licences
├── 01-credit-risk-models/
├── 02-portfolio-risk/
│   └── collection-strategy/     RL, optional
├── 03-ai-credit-process/
│   ├── credit-memo-assistant/   LLM
│   └── document-fraud/          image processing, optional
└── 04-ai-governance/
```

The parts share [data/](data/): the later parts reuse the same loans, so vintages, stress tests and model validation
all refer to the book built in part 01.
