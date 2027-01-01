"""Assumptions of the collection strategy. Transitions come from data; treatment effects and costs do not."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT.parents[1] / "data" / "raw" / "credit_card_default.csv"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
REPORTS = ROOT / "reports"
SEED = 7

HORIZON = 12  # months a delinquent account is worked before the book is closed
LGD = 0.85  # share of the balance lost when a card is written off at 6+ months late (assumed)

# Contact actions: cost per account per month (NT$) and relative uplift on the monthly chance to pay up to date.
# Assumed for illustration; a bank would measure the uplift with a champion-challenger test.
ACTIONS = {
    "No contact": {"cost": 0, "uplift": 0.00},
    "SMS / app reminder": {"cost": 5, "uplift": 0.10},
    "Phone call": {"cost": 60, "uplift": 0.30},
    "Field visit": {"cost": 600, "uplift": 0.60},
}

# Q-learning
EPISODES = 400_000
ALPHA_DECAY = 0.6  # learning rate = 1 / visits ** ALPHA_DECAY
EPSILON = 0.2
