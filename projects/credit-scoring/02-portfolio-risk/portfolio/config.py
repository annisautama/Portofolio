"""Every assumption of the portfolio risk part. Numbers that are not in the data live here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data" / "raw"
LOANS = DATA / "lending_club_36m_2013_2014.csv.gz"
CARDS = DATA / "credit_card_default.csv"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
REPORTS = ROOT / "reports"

TERM = 36
# Lending Club charges a loan off when it is about 120 days past due: five months after the last payment.
CHARGE_OFF_LAG_MONTHS = 5

# Expected credit loss (PSAK 109): calibrate on the book at one date, test on the book a year later.
CALIBRATION_DATE = "2014-06-30"
REPORTING_DATE = "2015-06-30"
# Stage 2: significant increase in credit risk = 1 or 2 monthly payments missed (30-89 days past due).
# Stage 3: credit-impaired = 3 or more payments missed (90+ days past due).
STAGE2_MISSED, STAGE3_MISSED = 1, 3

# Forward-looking scenarios: weight and multiplier on PD. Assumed, as a bank's economics team would set them.
SCENARIOS = {"upside": (0.20, 0.85), "base": (0.60, 1.00), "downside": (0.20, 1.40)}

# Stress tests on the book at the reporting date.
STRESS = {
    "PD x 1.5": {"pd_mult": 1.5, "lgd_add": 0.0},
    "LGD + 5 pp": {"pd_mult": 1.0, "lgd_add": 0.05},
    "Severe: PD x 2, LGD + 5 pp": {"pd_mult": 2.0, "lgd_add": 0.05},
}

# Risk appetite: limit (red) and early-warning trigger (amber). Assumed, for illustration.
APPETITE = {
    "cost_of_credit": {"label": "Cost of Credit (annual)", "trigger": 0.055, "limit": 0.065, "higher_is_worse": True},
    "wo_anr": {"label": "WO / ANR (annual)", "trigger": 0.060, "limit": 0.070, "higher_is_worse": True},
    "stage2_ratio": {"label": "Stage 2 share of balance", "trigger": 0.030, "limit": 0.050, "higher_is_worse": True},
    "stage3_ratio": {"label": "Stage 3 share of balance", "trigger": 0.015, "limit": 0.025, "higher_is_worse": True},
    "coverage": {"label": "ECL coverage of balance", "trigger": 0.050, "limit": 0.040, "higher_is_worse": False},
    "share_grade_d_to_g": {"label": "Balance in grades D-G", "trigger": 0.20, "limit": 0.25, "higher_is_worse": True},
    "roa": {"label": "ROA after credit loss and costs", "trigger": 0.010, "limit": 0.000, "higher_is_worse": False},
}
COST_OF_FUNDS, OPEX = 0.04, 0.03
