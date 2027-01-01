# Credit Scoring for Consumer Lending

**Turning risk models into credit policy and profit.** Four parts that follow a consumer loan book from the first
credit decision to the governance of the models and AI tools that make it. Real loan data throughout, except where
noted.

| Part | Scope | Techniques | Key result |
|---|---|---|---|
| **[01 · Credit risk models](01-credit-risk-models/)** | PD / LGD / EAD → cut-off → limit and pricing → profit | Statistics, ML | Repricing grade A, chosen on 2013 loans inside risk appetite, turns the 2014 book from −0.05 % to +0.13 % ROA |
| **[02 · Portfolio risk](02-portfolio-risk/)** | Vintage, roll rate, stress testing, ECL under PSAK 109, risk appetite, a report to the risk committee, and a [collection strategy](02-portfolio-risk/collection-strategy/) | Stress testing, RL | The probability-weighted allowance fell 5.3 % short of the loss that followed (US$ 4.3 M overlay); collection by bucket and balance costs 16 % less than no contact |
| **[03 · AI in the credit process](03-ai-credit-process/)** | A [credit memo assistant](03-ai-credit-process/credit-memo-assistant/) that cites the credit policy, and [document fraud detection](03-ai-credit-process/document-fraud/). The analyst still decides | LLM / NLP, image processing | 400 of 400 template-drafted memos pass eight checks, a local 3B LLM only 2 of 30; every injection note flagged; retyped amounts caught, copied ones not |
| **[04 · AI governance](04-ai-governance/)** | Validation of the credit model, the LLM and document detection, ending in a fit-for-use decision | Model validation | A validation exercise: three tools fit with conditions; the chat-model drafter on a local 3B LLM not fit (2 of 30 memos pass) |

📊 **Business briefings**, one deck per part (problem, evidence, value, plan): [01](01-credit-risk-models/reports/deck.pdf) · [02](02-portfolio-risk/reports/deck.pdf) · [03](03-ai-credit-process/reports/deck.pdf) · [04](04-ai-governance/reports/deck.pdf)

🇮🇩 **[What changes in Indonesia](indonesia-context.md):** SLIK, OJK rules, collectability and Lebaran, part by part.

🎮 **Would you lend?** A [browser game](01-credit-risk-models/app/would_you_lend.html) on 12 real loans: lend or decline, see what really happened, and find out why the safest loans lost money.

## How the parts connect

- Part 01's scorecard and CCF give the numbers in part 03's credit memos.
- Part 01's drift finding (losses 11 % above prediction on the next vintage) becomes part 02's under-reserved
  allowance and part 04's recalibration condition.
- Part 02's roll rates drive the collection strategy.
- Part 04 validates what parts 01 and 03 built.

## Layout

```
credit-scoring/
├── README.md
├── data/                        shared raw data, with sources and licences
├── 01-credit-risk-models/
├── 02-portfolio-risk/
│   └── collection-strategy/     RL
├── 03-ai-credit-process/
│   ├── credit-memo-assistant/   LLM
│   └── document-fraud/          image processing
└── 04-ai-governance/
```

Each part has its own tests, run in CI on every change. Portfolio case study, not affiliated with Lending Club.
