"""Fixed choices for the credit risk case study. Every assumption that is not in the data lives here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "data" / "raw"  # shared by every part of the credit scoring portfolio
RAW = DATA / "credit_card_default.csv"
LOANS = DATA / "lending_club_36m_2013_2014.csv.gz"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
REPORTS = ROOT / "reports"
APP = ROOT / "app"

SEED = 42
TEST_SIZE = 0.30
TARGET = "default"

# ---- PD and EAD: UCI credit card accounts ----------------------------------------------------------------------
# Columns never used by the PD model: protected or sensitive characteristics.
EXCLUDED = ["SEX", "MARRIAGE", "AGE", "EDUCATION"]

# Scorecard scaling: 600 points at odds of 50 good to 1 bad, 20 points to double the odds.
SCORE_BASE, ODDS_BASE, PDO = 600, 50, 20

# Credit conversion factor: drawdown of the undrawn limit between the April statement and the September statement
# (the last one before the missed payment), measured on accounts that then missed the payment.
CCF_UTIL_BINS = (0.0, 0.25, 0.50, 0.75, 0.90, 1.0)
CCF_MIN_UNDRAWN_SHARE = 0.05  # accounts with less than 5 % of the limit undrawn give no stable CCF

# ---- LGD, pricing, cut-off and profit: Lending Club 36-month loans -------------------------------------------
DEVELOPMENT_VINTAGE = 2013  # policy chosen on loans issued in 2013
VALIDATION_VINTAGE = 2014  # and checked out of time on loans issued in 2014
# Costs a lender carries besides credit loss, as a share of average receivables a year. Assumed; the app varies them.
COST_OF_FUNDS = 0.04
OPEX = 0.03
MIN_LOANS_PER_GRADE = 200  # fewer loans than this in a grade: too thin to price or cut on its own
# Risk appetite for the loss ratios, the same as in part 02: early-warning trigger (amber) and limit (red). Assumed.
# A policy is planned inside the triggers, not only inside the limits, so a worse vintage does not push it into red.
APPETITE = {"wo_anr": (0.060, 0.070), "coc": (0.055, 0.065)}
