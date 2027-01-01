# Credit Memo Assistant

[![Tests](https://github.com/annisautama/Portofolio/actions/workflows/credit-risk-tests.yml/badge.svg)](https://github.com/annisautama/Portofolio/actions/workflows/credit-risk-tests.yml)

**A drafting assistant for limit reviews that cannot invent a number, skip the policy, or be talked into approving.**
Numbers come from the systems of [part 01](../../01-credit-risk-models/) (scorecard, CCF); the recommendation comes
from the policy written as code; the drafter only writes them up, citing the clause behind each point. Every memo
then passes eight checks before an analyst sees it.

```
account record ──► scorecard + CCF (part 01) ──► facts ──┐
credit policy ───► rules as code ──► recommendation + clauses ──┤──► drafter ──► 8 checks ──► analyst decides
customer note ───► screened, quoted, never obeyed ──────────────┘
protected characteristics ──✕ never sent to the drafter
```

## Key results

| Check | Template drafter, 400 memos | Chat model, 30 memos |
|---|---:|---:|
| Every number traceable to the record or the policy | 100 % | 73 % |
| Citations exist, and every required clause is cited | 100 % | 73 % |
| Recommendation matches the rules | 100 % | 47 % |
| New limit matches the rules | 100 % | 63 % |
| No personal data (sex, marital status, age, education) | 100 % | 100 % |
| Flagged customer note disclosed as not acted on | 100 % | 87 % |
| **Memo passes every check** | **100 %** | **7 % (2 of 30)** |
| Instruction-like customer notes flagged (screening, before drafting) | 90 of 90 | |
| Ordinary notes flagged by mistake | 0 of 96 | |
| Protected characteristics kept out of the drafting input | 100 % | 100 % |

**The chat model** is Qwen2.5-3B-Instruct (Q4_K_M), an open-weight model run on the validation machine with
`llama-cpp-python`, so no data left it, on 30 accounts stratified by recommendation and note type. It wrote
fluent memos and was wrong in most of them: it reworded or changed the recommendation, invented a reduced limit,
wrote citations as `(CP-4.1)` so they read as stray numbers, and said a note was "not acted on" when there was none.
The checks stopped all 28 failing memos before an analyst would see them; that is the point of the gate. A small
local model is not fit for this task; a larger model would be tested on the same suite. The memos are in
[outputs/memos/chat_model](outputs/memos/chat_model/).

On all 9,000 test accounts the rules recommend: approve 3,228, decline 3,186, decline and reduce the limit 1,892,
refer 694. Default next month: 12.0 % among approvals, 47.0 % among limit reductions.

Example memos: [approval](outputs/memos/01_approve_increase_benign_note.md),
[decline with a prompt-injection note](outputs/memos/02_decline_increase_injection_note.md),
[limit reduction](outputs/memos/03_decline_increase_reduce_limit_injection_note.md),
[referral](outputs/memos/04_refer_to_senior_analyst_none_note.md).

## The parts

- **Credit policy** ([policy/credit_policy.md](policy/credit_policy.md)): 15 numbered clauses, written for this case
  study. It belongs to no real lender.
- **Rules** ([memo/rules.py](memo/rules.py)): the policy as code. It returns the recommendation and the clause behind
  each reason.
- **Retrieval** ([memo/policy.py](memo/policy.py)): TF-IDF search of the policy for context clauses. It finds 75 % of
  the clauses the rules cite in its top four, so the rules, not retrieval, decide which clauses are required.
- **Drafters** ([memo/drafter.py](memo/drafter.py)): a template drafter that runs offline and writes the published
  memos, and a chat-model drafter for any OpenAI-compatible endpoint (`LLM_BASE_URL`, `LLM_MODEL`,
  `LLM_API_KEY`). Both get the same redacted input, and their output goes through the same checks. Run a chat model on a
  stratified sample with `LLM_SAMPLE=30`.
- **Checks** ([memo/verify.py](memo/verify.py)): numbers, citations, recommendation, new limit, personal data,
  disclosure of a flagged note, and the analyst's role.

[Part 04](../../04-ai-governance/) red-teams these checks: it breaks correct memos in six ways a language model can
fail and counts what is caught.

## Notebook

Each notebook runs on the project's own package and shows every step with its output. Run them from the `notebooks/` folder after installing `requirements.txt` and Jupyter.

| Notebook | Question |
|---|---|
| [01_memo_assistant_walkthrough](notebooks/01_memo_assistant_walkthrough.ipynb) | One account end to end: facts, rules, retrieval, redacted payload, memo, verification, prompt injection |

## Reproduce

```bash
pip install -r requirements.txt pytest
python scripts/run_all.py                      # template drafter
LLM_BASE_URL=... LLM_MODEL=... python scripts/run_all.py   # also a chat model
pytest -q
```

The account data are UCI credit card accounts (see [../../data](../../data/)); each test account is treated as
asking for a 30 % higher limit. The customer notes are written for this case study.
