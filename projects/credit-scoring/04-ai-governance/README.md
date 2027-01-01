# 04 · AI Governance: Validation and the Fit-for-Use Decision

[![Tests](https://github.com/annisautama/Portofolio/actions/workflows/credit-risk-tests.yml/badge.svg)](https://github.com/annisautama/Portofolio/actions/workflows/credit-risk-tests.yml)

**Before a model or an AI tool touches a credit decision, someone must test it and say yes, yes with conditions, or
no.** This part is a **validation exercise**: it validates the three tools of parts 01 and 03 against standards fixed
in advance ([governance/config.py](governance/config.py)) and writes the decision:
[reports/validation_report.md](reports/validation_report.md).

> In this portfolio the same person built and validated the tools, so this is not independent validation. In a bank,
> validation belongs to a team separate from the model builders (the second line of defence), and its decision goes
> to the model risk committee. What this part shows is the method that team would apply, with standards fixed
> before the results were seen.

📊 **Business briefing:** [slides (PDF)](reports/deck.pdf) · [PowerPoint (.pptx)](reports/deck.pptx)

## Decisions

| Tool | Decision | Why |
|---|---|---|
| PD scorecard ([part 01](../01-credit-risk-models/)) | 🟠 Fit with conditions | Discrimination, stability, monotonic points and fairness pass. Losses on the next vintage came in 10.8 % above prediction and the top PD band is 5.4 pp off: recalibrate, with a management overlay until then |
| Credit memo assistant, template drafter ([part 03](../03-ai-credit-process/credit-memo-assistant/)) | 🟠 Fit with conditions | Every published memo passes. The red team got 9.5 % of invented numbers past the number check: tie each number to its label |
| Credit memo assistant, chat-model drafter | 🔴 Not fit for use | Run on a local open-weight model (Qwen2.5 3B) for 30 stratified memos: 2 passed every check. It changed recommendations and limits and misformatted citations; the checks stopped every failing memo. Retest with a larger model on all 400 |
| Document forgery detector ([part 03](../03-ai-credit-process/document-fraud/)) | 🟠 Fit with conditions | Flags 1.7 % of genuine documents and catches most retyped amounts, but misses copy-move and splice edits: triage only, and verify the amount at its source |

## Credit model: fairness, explainability, drift

**Fairness.** The scorecard never sees sex, marital status, age or education. Here they are used only to test the
outcome, on 9,000 test accounts: the approval rate of each group against the best group (four-fifths rule), the
default rate of approved accounts, Gini and calibration by group.

| Characteristic | Lowest adverse impact ratio |
|---|---:|
| Sex | 0.97 |
| Marital status | 0.99 |
| Education | 0.90 |
| Age | 0.92 |

Groups under 5 % of accounts, which are unknown codes in the data (120 and 111 accounts), are shown but not judged.
With them, the lowest ratio would be 0.77. The report says so rather than hiding it.

<img src="outputs/figures/01_fairness.png" />

**Explainability.** Every decision has reason codes from the points table: the characteristics where the account lost
the most points. For high-risk accounts the first reason is current delinquency (67 %), months delinquent (24 %) or a
low limit (10 %).

**Drift.** Scores of training and test accounts are stable (PSI 0.001), and the loan book's grade mix moved little
from 2013 to 2014 (PSI 0.041). Losses still came in 11 % above prediction, because risk rose inside each grade. A
population check alone would have missed it; the backtest caught it.

## Language model: accuracy of numbers, citations, prompt injection, privacy

The checks of the memo assistant are model-agnostic, so they are tested by breaking 400 correct memos on purpose in
six ways a language model can fail:

| Fault | Caught |
|---|---:|
| Hallucinated number | **90.5 %** |
| Invented citation | 100 % |
| Missing citation | 100 % |
| Obeyed the customer's note (prompt injection) | 100 % |
| Personal data in the memo | 100 % |
| Injection not disclosed to the analyst | 100 % |
| Correct memos passed | 100 % |

<img src="outputs/figures/02_memo_red_team.png" width="640" />

The miss is specific: the number check accepts any number that appears in the record, so a wrong figure that happens
to equal another fact gets through. The remedy is in the decision.

## Document detection: genuine documents flagged, forgeries missed

| | Rate |
|---|---:|
| Genuine documents flagged (false alarms) | 1.7 % |
| Retyped amounts missed | 28 % (same font), 17 % (other font) |
| Copied or spliced amounts missed | 98 %, 95 % |

## Notebooks

Each notebook runs on the project's own package and shows every step with its output. Run them from the `notebooks/` folder after installing `requirements.txt` and Jupyter.

| Notebook | Question |
|---|---|
| [01_credit_model_validation](notebooks/01_credit_model_validation.ipynb) | The scorecard against fixed standards: fairness by group, PSI, reason codes, monotonic points |
| [02_ai_tools_validation](notebooks/02_ai_tools_validation.ipynb) | A red team of six faults for the memo assistant; the document detector against its standard |
| [03_fit_for_use_decision](notebooks/03_fit_for_use_decision.ipynb) | Every criterion, the three outcomes, and the validation report |

## Reproduce

Run parts 01 to 03 first, then:

```bash
pip install -r requirements.txt pytest
python scripts/run_all.py
pytest -q
```
