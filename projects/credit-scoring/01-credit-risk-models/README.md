# Credit Risk Loss Modeling & Profitability Optimization

<p align="center"><b>From Risk Modeling → Credit Strategy → Bottom-Line Impact</b></p>

<p align="center">
<img src="https://img.shields.io/badge/Python-3.13-blue?logo=python" />
<img src="https://img.shields.io/badge/Credit%20Risk-PD%20%7C%20LGD%20%7C%20EAD-orange" />
<img src="https://img.shields.io/badge/Modeling-WoE%20Scorecard%20%7C%20Scikit--Learn-green" />
<img src="https://img.shields.io/badge/Analytics-Profitability-purple" />
<a href="../../../.github/workflows/credit-risk-tests.yml"><img src="https://github.com/annisautama/Portofolio/actions/workflows/credit-risk-tests.yml/badge.svg" /></a>
</p>

📊 **Business briefing:** [slides (PDF)](reports/deck.pdf) · [PowerPoint (.pptx)](reports/deck.pptx)

## 📝 The Argument in One Paragraph

A scorecard is worth only the decisions it changes. On Lending Club's 2013 loans the safest grade, A, lost money
once funding and operating costs are paid (ROA −0.73 %). Declining it earns more but pushes write-offs past their
limit on the next vintage; repricing it by +0.73 pp keeps the book inside risk appetite. Everything below is the
appendix to that argument: each technique, the code that runs it, the notebook that shows it, and one command to
rerun it. The scorecard itself is read the same way, as a sum of evidence whose uncertainty, double counting
and boosting limits are measured rather than assumed ([section](#-the-scorecard-as-evidence)).

## 🚀 Professional Impact

<table>
<tr>
<td align="center" width="50%">
Cost of Credit
<h1>11.00% → 8.24%</h1>
<b>▼ 2.76 percentage points</b>
</td>
<td align="center" width="50%">
WO / ANR
<h1>8.80% → 6.10%</h1>
<b>▼ 2.70 percentage points</b>
</td>
</tr>
</table>

Developed and deployed an advanced loss modeling framework that supported a reduction in Cost of Credit from 11.0% to
8.24% and WO/ANR from 8.8% to 6.1%. The implementation showed how loss modeling and credit strategy connect to
measurable portfolio outcomes.

This case study reconstructs the analytical framework behind that initiative.

## 🎯 Business Objective

Credit risk modeling should go beyond predictive performance. The objective is to connect:

**Risk Model → Credit Decision → Portfolio Loss → Financial Impact**

> How can PD, LGD, and EAD modeling be translated into credit policy decisions and ultimately improve portfolio
> economics?

This repository answers that question end to end on two public datasets of real loans, with code, tests and an
interactive simulator. Each result uses the data that can support it:

| Step | Data | Why this data |
|---|---|---|
| PD scorecard, EAD of a credit line (CCF) | 30,000 credit card accounts, Taiwan 2005 (UCI) | Six monthly statements per account: repayment behaviour, balances and limits |
| LGD, EAD of a loan, pricing, cut-off, profit | 262,991 Lending Club 36-month loans issued 2013–2014 | Every loan has run to the end, with real interest, charge-offs and recoveries, so profit is realised cash, not a forecast |

## 📈 Key Results

**1. The best policy reprices the safest grade instead of declining it, and stays inside risk appetite.** The 2013
loans set the policy; the 2014 loans test it out of time. Every option is checked against the loss-ratio appetite of
the portfolio (part 02): WO / ANR trigger 6.0 %, limit 7.0 %; Cost of Credit trigger 5.5 %, limit 6.5 %. The rule: take
the highest ROA among the policies that stay **inside the triggers** on 2013 loans, so a worse vintage does not push
the book past a limit.

| Policy, chosen on 2013 loans | Approval | WO / ANR 2013 → 2014 | Cost of Credit 2013 → 2014 | ROA 2013 | ROA 2014 (out of time) | Profit 2014 |
|---|---|---|---|---|---|---|
| Approve every grade at list price | 100 % | 5.15 % → 5.87 % 🟢 | 4.49 % → 5.11 % 🟢 | 1.38 % | **−0.05 %** | −$1.4 M |
| **Reprice grade A by +0.73 pp, approve all (recommended)** | 100 % | 5.15 % → 5.87 % 🟢 | 4.49 % → 5.11 % 🟢 | 1.54 % | **+0.13 %** | **+$3.5 M** |
| Decline grade A, approve B–G | 78 % | 6.06 % 🟠 → **7.21 % 🔴** | 5.29 % → 6.27 % 🟠 | 1.94 % | +0.35 % | +$6.9 M |

*🟢 inside the trigger · 🟠 over the trigger · 🔴 over the limit. ROA: interest and fees less net credit loss, cost of
funds (4 %) and operating cost (3 %), as a share of average receivables. The costs and the appetite are assumptions; the
simulator varies the costs and shows the appetite status.*

The grade that lost money was the **safest** one: grade A defaulted least (4.6 % of 2013 loans) but its 7.7 % rate did
not cover credit loss plus 7 % of costs. The answer is its **price**, not its approval:

- **Reprice grade A (recommended).** +0.73 pp brings grade A to break-even on 2013 loans. In 2014 the book turns
  from −0.05 % to +0.13 % ROA (+$4.9 M) with loss ratios unchanged and green. ROA stays under the 1.0 % early-warning
  trigger, so the price is reviewed again after recalibration (part 02). The risk is that grade A borrowers leave for
  a cheaper lender. WO / ANR starts at 5.87 %, close to its trigger: it turns amber once **12 %** of grade A leaves,
  Cost of Credit at 40 %, and WO / ANR reaches its 7.0 % limit only when 88 % has left. So the new price is tracked
  monthly by grade A applications and take-up, with the trigger as the early warning it is meant to be.
- **Decline grade A (not recommended under the current appetite).** It earns $3.4 M more in 2014, but on 2013 loans it
  already sat over the WO / ANR trigger (6.06 %), and on 2014 loans it breached the limit (7.21 %) and crossed the Cost of
  Credit trigger (6.27 %). The ratios rise because the safest balance leaves the denominator: net credit loss in
  dollars actually **falls**, from $134.5 M to $123.1 M. If the committee prefers this option, the case is to change
  the appetite, not to breach it: move the WO / ANR limit to 7.5 % and add a limit on net credit loss in dollars, which
  measures the loss itself rather than its share of a smaller book.

**2. Risk drifted between vintages, and the margin went with it.** PD by grade measured on 2013 loans, with their LGD
and EAD, predicts a net loss of 5.94 % of the amount lent in 2014; the 2014 loans lost 6.57 %, **11 % more**. Default
rates rose in every grade while interest rates fell in most, so the whole book went from +1.38 % to −0.05 % ROA. That is the case for
vintage monitoring and a stress buffer (part 2 of this portfolio).

**3. The PD scorecard ranks risk on unseen accounts and stays explainable.** A points-based logistic scorecard with
seven behavioural characteristics reaches Gini **0.48** on the 30 % test set (0.52 on training); a gradient boosting
challenger reaches 0.55 (0.60 on training). Both are calibrated by tenth of predicted PD. Sex, marital status, age
and education are not used.

**4. Recovery is small and stable; exposure depends on the product.**

- LGD: after charge-off, debt sales recovered about 13 % of what was owed, so **LGD ≈ 87 %** in both vintages and
  every grade.
- EAD on a loan: from 50 % of the amount lent (grade A) to 71 % (grade F), because riskier loans default earlier.
- EAD on a credit line: before default, cardholders drew **15–36 %** of their open limit (CCF), so EAD was 1.42 × the
  balance. Cardholders who did not default drew about as much (24 % against 24 %), so a drawdown alone is no warning
  sign. Closing the open limit of the riskiest 10 % by PD cuts expected loss by only 4 %: those accounts have little
  limit left to close.

## 🧭 Techniques Index

One row per method: where the code lives, where it is shown step by step, and what it produces.

| Technique | Code | Notebook | Output |
|---|---|---|---|
| Weight of evidence binning, information value, monotonic bad rates | [`woe.py`](src/credit/woe.py) | [01](notebooks/01_data_and_features.ipynb) | [IV per characteristic](outputs/tables/information_value.csv) |
| WoE standard errors, IV noise floor (permutation), naive Bayes vs logistic, boosted stumps as points, calibration (ECE), Gini inside a cut-off | [`evidence.py`](src/credit/evidence.py) | [05](notebooks/05_scorecard_as_evidence.ipynb) | [figure](outputs/figures/08_scorecard_as_evidence.png), [comparison](outputs/tables/evidence_model_comparison.csv) |
| Logistic points scorecard (600 at 50:1, 20 PDO) vs gradient boosting challenger | [`scorecard.py`](src/credit/scorecard.py) | [02](notebooks/02_pd_scorecard.ipynb) | [points table](outputs/tables/scorecard_points.csv), [calibration](outputs/figures/01_pd_calibration.png) |
| Credit conversion factor by utilisation band; limit-closing savings | [`exposure.py`](src/credit/exposure.py) | [03](notebooks/03_ead_and_limits.ipynb) | [CCF](outputs/figures/02_ccf.png) |
| Realised LGD from recoveries; PD × LGD × EAD by grade | [`loans.py`](src/credit/loans.py) | [04](notebooks/04_lgd_pricing_profit.ipynb) | [EL by grade](outputs/figures/03_pd_lgd_ead.png) |
| Cut-off sweep, WO / ANR, Cost of Credit, ROA against appetite | [`loans.py`](src/credit/loans.py) | [04](notebooks/04_lgd_pricing_profit.ipynb) | [table](outputs/tables/cutoff_by_grade.csv), [animation](outputs/figures/07_cutoff_sweep.gif) |
| Break-even repricing; policy chosen on 2013, tested out of time on 2014 | [`loans.py`](src/credit/loans.py) | [04](notebooks/04_lgd_pricing_profit.ipynb) | [metrics](reports/metrics.json) |

## 🧩 End-to-End Architecture

```
                  CUSTOMER DATA
                       │
                       ▼
            ┌────────────────────┐
            │ DATA PREPARATION   │
            │                    │
            │ Cleaning           │
            │ Feature Engineering│
            │ Segmentation       │
            └─────────┬──────────┘
                      │
      ┌───────────────┼───────────────┐
      ▼               ▼               ▼
┌──────────┐    ┌──────────┐    ┌──────────┐
│    PD    │    │   LGD    │    │   EAD    │
│  MODEL   │    │  MODEL   │    │  MODEL   │
└────┬─────┘    └────┬─────┘    └────┬─────┘
     │               │               │
     └───────────────┼───────────────┘
                     ▼
            ┌─────────────────┐
            │ EXPECTED LOSS   │
            │                 │
            │   PD × LGD × EAD│
            └────────┬────────┘
                     │
                     ▼
            ┌─────────────────┐
            │ CUT-OFF         │
            │ SIMULATION      │
            │                 │
            │ Score / PD      │
            │ Approval Rate   │
            └────────┬────────┘
                     │
       ┌─────────────┼─────────────┐
       ▼             ▼             ▼
   ┌───────┐     ┌───────┐     ┌───────┐
   │  WO   │     │  ANR  │     │  CoC  │
   └───┬───┘     └───┬───┘     └───┬───┘
       │             │             │
       └─────────────┼─────────────┘
                     ▼
           ┌────────────────────┐
           │   PROFITABILITY    │
           │                    │
           │ Revenue            │
           │ Funding Cost       │
           │ Credit Loss        │
           │ Operating Cost     │
           └────────────────────┘
```

## 📊 Risk Modeling Framework

### 01 · Probability of Default (PD)

Probability that a card account misses its next payment.

- Nine behavioural characteristics from six statements: months delinquent, worst and current delinquency, limit,
  utilisation and its change, payment ratios.
- Weight-of-evidence binning with monotonic bad rates; characteristics with information value below 0.02 dropped.
- Logistic scorecard scaled to 600 points at 50:1 odds, 20 points to double the odds
  ([points table](outputs/tables/scorecard_points.csv)).
- Gradient boosting challenger; Gini, KS and calibration on a stratified 30 % test set.

<img src="outputs/figures/01_pd_calibration.png" width="470" />

For Lending Club loans, PD per grade is the share of loans charged off.

### 02 · Loss Given Default (LGD)

```
LGD = 1 − recoveries from debt sale ÷ EAD
```

Measured loan by loan on every charged-off loan.

### 03 · Exposure at Default (EAD)

```
Loan:        EAD = amount lent − principal repaid before charge-off
Credit line: EAD = balance + CCF(utilisation band) × undrawn limit
```

<img src="outputs/figures/02_ccf.png" width="470" />

### 04 · Expected Loss (EL)

```
Expected Loss = PD × LGD × EAD
```

<img src="outputs/figures/03_pd_lgd_ead.png" />

## 🔬 The Scorecard as Evidence

A points scorecard is a sum of evidence: each bin's WoE is a log likelihood ratio, ln P(bin | good) / P(bin | bad),
and IV is the symmetric (Jeffreys) divergence between the good and bad distributions. Read that way, four questions
follow that the usual rules of thumb skip ([notebook 05](notebooks/05_scorecard_as_evidence.ipynb),
[`evidence.py`](src/credit/evidence.py)):

| Question | What the data says |
|---|---|
| How sure is each WoE? | Standard error √(1/good + 1/bad) per bin. 4 of the 37 bins have a 95 % interval that covers zero: they carry no evidence and could merge ([table](outputs/tables/woe_with_confidence.csv)) |
| How much IV does noise give? | IV is never negative, so pure noise gives about (k − 1) / n_eff. On 21,000 accounts every characteristic is far above that floor ([table](outputs/tables/iv_with_noise_floor.csv)). On a 300-account sample, utilisation shows IV 0.05, which passes the usual 0.02 rule, yet shuffled labels beat it 12 % of the time |
| Is adding WoE enough? | Summing WoE is naive Bayes. The three delinquency characteristics correlate at 0.79 on the WoE scale, so the summed evidence is 2.9 times too strong: calibration error 15.8 %. One temperature slope brings it to 1.9 %, the logistic scorecard to 1.6 %, with the ranking unchanged |
| Can boosting stay a scorecard? | Gradient boosting on depth-1 trees splits one characteristic per tree, so it is additive: 300 stumps collapse exactly into 49 point steps ([points](outputs/tables/boosted_scorecard_points.csv)). Gini 0.52 against 0.48 for the champion and 0.55 for the unrestricted challenger: most of the gain, still one table |
| What does Gini mean after a cut-off? | The same champion shows Gini 0.48 on all accounts, 0.31 on the best 90 % and 0.21 on the best 80 %. The rejected tail holds the accounts that are easiest to rank, so monitoring must compare Gini at equal approval rate, never booked accounts against development |

<img src="outputs/figures/08_scorecard_as_evidence.png" />

## 🎚️ Credit Cut-off Simulation

For every cut-off (approve grade A down to grade X) the pipeline reports approval rate, bad rate, WO / ANR, Cost of
Credit, yield, ROA and profit ([table](outputs/tables/cutoff_by_grade.csv)).

| Metric | Definition used here |
|---|---|
| ANR | Average receivables × years on book, from interest paid ÷ rate |
| WO / ANR | Principal charged off ÷ ANR |
| Cost of Credit | Charge-offs less recoveries ÷ ANR |
| Yield | Interest and late fees ÷ ANR |
| ROA | (Revenue − net credit loss − cost of funds − operating cost) ÷ ANR |

<img src="outputs/figures/04_risk_adjusted_yield.png" width="640" />

The same sweep, one grade at a time. On 2013 loans ROA clears the 1.0 % trigger from A–C down; on 2014 loans the
whole curve sits under zero, which is why the policy has to change price, not only the cut-off
([`scripts/make_cutoff_gif.py`](scripts/make_cutoff_gif.py)):

<p align="center"><img src="outputs/figures/07_cutoff_sweep.gif" width="760" /></p>

A grade with fewer than 200 loans is too thin to judge on its own and takes the decision of the grade above it.

## 💰 Pricing

The break-even price change per grade is the rate at which its ROA is zero. On 2013 loans only grade A needed more
(+0.73 pp). On 2014 loans grade A needed +1.24 pp and grade E +0.36 pp, while B, C, D and F had room. A price change
is evaluated on the same customers, which assumes they would still borrow and repay; in practice a price rise loses
some of the best applicants, so this is the upper bound of the gain.

## 🖥️ Cut-off and Pricing Simulator

[`app/pricing_cutoff_simulator.html`](app/pricing_cutoff_simulator.html) is a single file that works offline: tick the
grades to approve, move each grade's price, change the cost of funds and operating cost, and switch between the 2013
and 2014 loans. WO / ANR and Cost of Credit show their risk appetite status (green, amber over the trigger, red over
the limit), so a policy that earns more but breaks appetite is visible at once. Download it and open it in a browser.

<img src="outputs/figures/05_app.png" />

## 🎮 Would You Lend? A Game on Real Loans

[`app/would_you_lend.html`](app/would_you_lend.html): you are the lender for 12 real loans issued in 2014. You see what
the lender saw (grade, rate, amount, purpose, and how often that grade's loans went unpaid the year before), lend or
decline, and then the loan plays out as it really did, with its profit after the cost of funds. Two rules play along:
lend to everyone, and the policy this project chose on 2013 loans (grade A repriced). The twist at the end: the safest grade lost money.
One offline file: download it and open it in a browser. Built by `python app/build_game.py`.

<p align="center"><img src="outputs/figures/06_would_you_lend.gif" width="560" /></p>

## 🧠 What This Project Demonstrates

<table> <tr> <td>Risk Modeling</td> <td>PD / LGD / EAD</td> </tr> <tr> <td>Credit Analytics</td> <td>Score & Cut-off Simulation</td> </tr> <tr> <td>Portfolio Risk</td> <td>Expected Loss / WO / ANR</td> </tr> <tr> <td>Financial Analytics</td> <td>CoC / Revenue / Profitability</td> </tr> <tr> <td>Data Science</td> <td>Feature Engineering / Model Development</td> </tr> <tr> <td>Business Translation</td> <td>Risk Model → Credit Decision → Economics</td> </tr> </table>

## 📓 Notebooks

Each notebook runs on the project's own package and shows every step with its output. Run them from the `notebooks/` folder after installing `requirements.txt` and Jupyter.

| Notebook | Question |
|---|---|
| [01_data_and_features](notebooks/01_data_and_features.ipynb) | What in six months of card behaviour predicts default? Features, WoE bins, information value |
| [02_pd_scorecard](notebooks/02_pd_scorecard.ipynb) | The points scorecard against a gradient boosting challenger: Gini, calibration, points table |
| [03_ead_and_limits](notebooks/03_ead_and_limits.ipynb) | How much of the open limit is drawn before default, and what closing it saves |
| [04_lgd_pricing_profit](notebooks/04_lgd_pricing_profit.ipynb) | PD × LGD × EAD by grade, risk-adjusted yield, and a policy chosen on 2013 inside risk appetite and tested on 2014 |
| [05_scorecard_as_evidence](notebooks/05_scorecard_as_evidence.ipynb) | WoE and IV with their uncertainty, naive Bayes vs logistic, boosted stumps as a points table, Gini inside a cut-off |

## ▶️ Reproduce

```bash
pip install -r requirements.txt -r requirements-test.txt
make all     # models, evidence, tables, figures, reports/*.json, simulator, game, animation
make test    # pytest
```

Without `make`: `python scripts/run_all.py`, `python scripts/evidence.py`, then `python app/build_app.py` and `python scripts/make_cutoff_gif.py`.

```
src/credit/   features.py · woe.py · scorecard.py · exposure.py · loans.py · config.py (every assumption)
scripts/      run_all.py · evidence.py · make_cutoff_gif.py
app/          template.html · build_app.py · pricing_cutoff_simulator.html
outputs/      figures/ · tables/
reports/      metrics.json
../data/      raw data, shared with the other parts of credit scoring
```

## 🛠️ Technology

Python · Pandas · NumPy · Scikit-learn · Matplotlib · pytest · ruff · GitHub Actions · HTML / JavaScript

## 📖 Further Reading

- Siddiqi, N. (2017). *Intelligent Credit Scoring: Building and Implementing Better Credit Risk Scorecards*, 2nd ed.
  Wiley. Weight of evidence, information value and points scaling as used in notebook 01–02.
- Thomas, L., Crook, J. and Edelman, D. (2017). *Credit Scoring and Its Applications*, 2nd ed. SIAM. Scoring for
  profit, not only for default, as in notebook 04.
- Basel Committee on Banking Supervision (2005). *An Explanatory Note on the Basel II IRB Risk Weight Functions*. How
  PD, LGD and EAD combine into expected and unexpected loss.
- IFRS Foundation. *IFRS 9 Financial Instruments* (PSAK 109 in Indonesia). Expected credit loss, used in part 02.

## 📚 Data

- Yeh, I-C. and Lien, C-H. (2009). *Default of Credit Card Clients*. UCI Machine Learning Repository, CC BY 4.0.
- *Online-P2P-Lending* (Lending Club and Prosper loans), OpenML dataset 43502, CC BY-SA 4.0. Lending Club 36-month
  loans issued 2013–2014 are used. See [../data/README.md](../data/README.md).

## ⚠️ Disclaimer

The professional impact figures above come from a production use case whose data, model parameters and business
logic are confidential and not included. Everything else in this repository is built on the public data listed
above. Portfolio case study, not affiliated with Lending Club or the UCI repository.

<p align="center"><b>Risk Modeling → Credit Decision → Portfolio Economics</b></p>
