"""Settings of the credit memo assistant. Policy thresholds mirror policy/credit_policy.md."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PART1 = ROOT.parents[1] / "01-credit-risk-models"  # the PD scorecard and CCF come from part 01
POLICY = ROOT / "policy" / "credit_policy.md"
OUTPUTS = ROOT / "outputs"
REPORTS = ROOT / "reports"
SEED = 11

LOW_PD, HIGH_PD = 0.10, 0.25  # CP-2.1
LGD = 0.85  # CP-2.2
MAX_INCREASE = 0.50  # CP-3.4
MAX_LIMIT = 800_000  # CP-3.4
MAX_EL_SHARE = 0.04  # CP-3.5
HIGH_UTILISATION = 0.90  # CP-3.3
REDUCE_TO_BALANCE_PLUS = 0.10  # CP-4.2

# Each test account is treated as asking for a 30 % higher limit: the UCI data has no real requests.
REQUESTED_INCREASE = 0.30

# Columns that may never reach a drafting model (CP-1.3, CP-5.3).
PROTECTED = ["SEX", "MARRIAGE", "AGE", "EDUCATION"]
