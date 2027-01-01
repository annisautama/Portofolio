"""Validation standards. Thresholds are this portfolio's model risk policy, set before looking at the results."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CS = ROOT.parent
PART1, PART2 = CS / "01-credit-risk-models", CS / "02-portfolio-risk"
MEMO, DOCS = CS / "03-ai-credit-process" / "credit-memo-assistant", CS / "03-ai-credit-process" / "document-fraud"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
REPORTS = ROOT / "reports"
SEED = 5

STANDARDS = {
    # credit model
    "gini_min": 0.40,
    "gini_gap_max": 0.05,  # train minus test
    "calibration_gap_max": 0.05,  # largest |predicted - observed| over tenths of PD
    "adverse_impact_min": 0.80,  # approval rate of a group / highest group (four-fifths rule)
    "group_calibration_gap_max": 0.05,
    "min_group_share": 0.05,  # smaller groups (unknown codes) are reported but too thin to judge
    "psi_stable": 0.10,
    "psi_action": 0.25,
    "backtest_gap_max": 0.05,  # realised loss vs predicted
    # memo assistant
    "memo_pass_min": 1.00,  # every published memo passes every check
    "fault_detection_min": 0.95,
    # document detection
    "genuine_flag_max": 0.05,
    "forgery_catch_min": 0.70,  # for each forgery type the tool claims to cover
}
APPROVE_BELOW_PD = 0.25  # the policy's high risk band starts here (CP-2.1)
