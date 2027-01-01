# Collection Strategy with Reinforcement Learning

[![Tests](https://github.com/annisautama/Portofolio/actions/workflows/credit-risk-tests.yml/badge.svg)](https://github.com/annisautama/Portofolio/actions/workflows/credit-risk-tests.yml)

**Who should the collections team contact, and how?** A reminder costs almost nothing; a call costs more; a field
visit costs most. The right choice depends on how late the account is and how much it owes.

## Key results

| Policy | Expected loss + contact cost per delinquent account (12 months) |
|---|---:|
| **Optimal (dynamic programming)** | **NT$ 1,301** |
| Q-learning, learned only from simulated episodes | NT$ 1,328 (2.1 % from the optimum) |
| Always call | NT$ 1,373 |
| Rule: SMS at 1-2 months late, call at 3-5 | NT$ 1,402 |
| Always SMS / app reminder | NT$ 1,423 |
| No contact | NT$ 1,547 |
| Always visit | NT$ 2,600 |

- The best policy costs **16 % less than no contact** and 5 % less than the best single treatment: about
  NT$ 246,000 saved per 1,000 delinquent accounts.
- It contacts by balance, not only by bucket: no contact for low balances, a reminder for middle balances, a call for
  high balances. Field visits never pay at the assumed costs.
- The shape of the policy holds when the assumed effects are halved or the costs doubled; only the size of the
  saving changes (5 % to 25 %, [sensitivity](reports/metrics.json)).

<img src="outputs/figures/01_policy_comparison.png" width="640" />

## How it works

- **Environment from data.** States are delinquency bucket (1-2 or 3-5 months late) x balance band (three bands).
  Monthly transitions without contact are measured on 17,548 month-pairs of 30,000 real credit card accounts
  ([table](outputs/tables/transitions_without_contact.csv)). 6+ months late is written off, losing 85 % of the
  balance.
- **Actions, assumed.** No contact, SMS / app reminder, phone call and field visit, with a cost per month and a
  relative lift in the chance to pay up to date (0 %, 10 %, 30 %, 60 %). A lender would measure these lifts with a
  champion-challenger test; here they are inputs in [collection/config.py](collection/config.py).
- **Two solvers.** Dynamic programming solves the Markov decision process exactly. Q-learning learns the same policy
  without seeing the transition table, from 400,000 simulated collection episodes, as it would from a live
  champion-challenger programme.

## Notebook

Each notebook runs on the project's own package and shows every step with its output. Run them from the `notebooks/` folder after installing `requirements.txt` and Jupyter.

| Notebook | Question |
|---|---|
| [01_collection_strategy_rl](notebooks/01_collection_strategy_rl.ipynb) | The collection problem as a Markov decision process: solved exactly, learned by Q-learning, stress-tested |

## Reproduce

```bash
pip install -r requirements.txt pytest
python scripts/run_all.py
pytest -q
```

Data: UCI Default of Credit Card Clients (Yeh & Lien, 2009, CC BY 4.0). Treatment effects and costs are assumptions.
