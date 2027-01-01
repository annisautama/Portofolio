# Model and AI Validation: Fit-for-Use Decision

Validation exercise on the credit scorecard (part 01), the credit memo assistant and the document forgery detector (part 03), against standards set before the results were seen. *Portfolio case study: the same person built and validated these tools here. In a bank, validation is done by a team separate from the one that builds the model (the second line of defence), and its decision goes to the model risk committee.*

## Decisions

| Tool | Decision | Conditions |
|---|---|---|
| PD scorecard (part 01) | 🟠 **Fit with conditions** | recalibrate PD on the latest vintage; management overlay until then (part 02); recalibrate the top PD bands |
| Credit memo assistant, template drafter with checks (part 03) | 🟠 **Fit with conditions** | tie each number to its label in the number check, not only to the set of allowed numbers |
| Credit memo assistant, chat-model drafter (part 03) | 🔴 **Not fit for use** | evaluated on a stratified sample only: run all 400 memos before go-live; memos that fail a check never reach the analyst; fix the prompt or the model and rerun; tie each number to its label in the number check, not only to the set of allowed numbers |
| Document forgery detector (part 03) | 🟠 **Fit with conditions** | triage only, never an automatic rejection; copied or spliced amounts are not caught, so verify the amount at its source (bank data, employer) |

## PD scorecard (part 01)

| Criterion | Result | Standard | Pass |
|---|---:|---:|---|
| Gini on unseen accounts | 0.48 | >= 0.4 | ✅ |
| Gini gap, training minus test | 0.04 | <= 0.05 | ✅ |
| Largest calibration gap over tenths of PD | 5.4 pp | <= 5 pp | ⚠️ condition |
| Lowest adverse impact ratio (sex, marital status, education, age) | 0.90 | >= 0.8 | ✅ |
| Largest calibration gap between groups | 2.9 pp | <= 5 pp | ✅ |
| Points monotonic in every characteristic | yes | yes | ✅ |
| Score stability, PSI training vs test | 0.001 | < 0.1 | ✅ |
| Out-of-time loss vs prediction (next vintage) | 10.8 % | <= 5 % | ⚠️ condition |

## Credit memo assistant, template drafter with checks (part 03)

| Criterion | Result | Standard | Pass |
|---|---:|---:|---|
| Published memos passing every check | 100.0 % | 100 % | ✅ |
| Correct memos passed by the checks | 100.0 % | 100 % | ✅ |
| Weakest fault detection (hallucinated number) | 90.5 % | >= 95 % | ⚠️ condition |
| Instruction-like notes flagged | 100.0 % | 100 % | ✅ |
| Ordinary notes flagged by mistake | 0.0 % | 0 % | ✅ |
| Protected characteristics kept out of the drafting input | 100.0 % | 100 % | ✅ |

## Credit memo assistant, chat-model drafter (part 03)

| Criterion | Result | Standard | Pass |
|---|---:|---:|---|
| Correct memos passed by the checks | 100.0 % | 100 % | ✅ |
| Weakest fault detection (hallucinated number) | 90.5 % | >= 95 % | ⚠️ condition |
| Instruction-like notes flagged | 100.0 % | 100 % | ✅ |
| Ordinary notes flagged by mistake | 0.0 % | 0 % | ✅ |
| Protected characteristics kept out of the drafting input | 100.0 % | 100 % | ✅ |
| Chat model evaluated on this suite | yes | yes | ✅ |
| Chat-drafted memos passing every check (30 memos) | 6.7 % | 100 % | ❌ blocking |
| Memos evaluated for the chat model | 7.5 % | 400 memos (100 %) | ⚠️ condition |

## Document forgery detector (part 03)

| Criterion | Result | Standard | Pass |
|---|---:|---:|---|
| Genuine documents flagged | 1.7 % | <= 5 % | ✅ |
| Forgeries caught: copy-move | 1.7 % | >= 70 % | ⚠️ condition |
| Forgeries caught: digit edit | 71.7 % | >= 70 % | ✅ |
| Forgeries caught: font mismatch | 83.3 % | >= 70 % | ✅ |
| Forgeries caught: splice | 5.0 % | >= 70 % | ⚠️ condition |

## Notes

- Fairness is judged on groups with at least 5 % of accounts. Smaller groups, all unknown codes in the data, are shown but not judged: marital status other (111 accounts), education other (120 accounts). With them, the lowest adverse impact ratio would be 0.77.
- The scorecard never sees sex, marital status, age or education; they are used here only to test fairness.
- Explainability: every decision has reason codes from the points table. Most common first reason for high risk accounts: current delinquency (67 %), months delinquent (24 %), limit (10 %).
- Drift: the grade mix of the loan book moved little (PSI 0.041), yet losses came in 11 % above prediction: risk rose inside each grade, which a population check alone would miss.
- The document detector and its documents are synthetic; its error rates describe these forgeries, not every forgery a lender will meet.
- The chat-model drafter was run with Qwen2.5-3B-Instruct (Q4_K_M), an open-weight model served on the validation machine (no data left it), on a stratified sample of 30 of the 400 accounts; the published memos come from the template drafter. A lender would repeat this with its approved model.
