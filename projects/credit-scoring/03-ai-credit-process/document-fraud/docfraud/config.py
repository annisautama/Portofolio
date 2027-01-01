"""Settings of the document fraud detector."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
REPORTS = ROOT / "reports"
SEED = 1
N_GENUINE, N_PER_FORGERY = 800, 200
TEST_SIZE = 0.30
# Share of genuine documents the analyst team accepts to review in vain: sets the alert threshold.
GENUINE_FLAG_RATE = 0.05
