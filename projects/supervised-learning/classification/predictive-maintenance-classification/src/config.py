"""Central configuration: paths, column definitions and business assumptions."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
FINAL_MODEL_PATH = MODELS_DIR / "final_model.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET = "Machine failure"

# Identifiers carry no physical signal.
ID_COLUMNS = ["UDI", "Product ID"]

# Failure-mode flags are *consequences* of the target (Machine failure = OR of them).
# Using them as features would be target leakage, so they are excluded from training
# and kept only for diagnostic analysis.
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]

CATEGORICAL_FEATURES = ["Type"]
RAW_NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
ENGINEERED_FEATURES = [
    "temp_diff_k",
    "power_w",
    "strain_min_nm",
    "strain_ratio",
]
NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# --- Business assumptions (illustrative; replace with plant finance figures) ---
# Missed failure (FN): unplanned downtime + emergency repair + scrap.
COST_FALSE_NEGATIVE = 10_000
# False alarm (FP): one unnecessary inspection by a technician.
COST_FALSE_POSITIVE = 500
# Correctly flagged failure (TP): planned maintenance still costs something.
COST_TRUE_POSITIVE = 1_500

# Risk bands used by the application (applied on calibrated probability).
RISK_BANDS = {"low": 0.40, "high": 0.70}
