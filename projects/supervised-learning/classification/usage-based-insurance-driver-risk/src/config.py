"""Central configuration: data source, trips, features, risk classes and business assumptions."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "polidriving"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
FINAL_MODEL_PATH = MODELS_DIR / "final_model.joblib"

# POLIDriving (Marcillo et al., Applied Sciences 2024), pinned to one commit for reproducibility.
SOURCE_REPO = "laboratorioAI/polidriving_dataset"
SOURCE_COMMIT = "b8037b496742dca139931cc91082dce14ce92df5"
SOURCE_FILES = [
    "alonso/20240208_120000/20240208_120000_pre.csv",
    "alonso/20240208_120000/20240208_120000_lab.csv",
    "labeled/20240208_120000_vld.csv",
    "furious/20240111_185718/20240111_185718_pre.csv",
    "furious/20240111_185718/20240111_185718_lab.csv",
    "andres/20231222_134710/20231222_134710_pre.csv",
    "andres/20231222_134710/20231222_134710_lab.csv",
    "alonso/20231229_151643/20231229_151643_pre.csv",
    "alonso/20240103_141959/20240103_141959_pre.csv",
    "pablo/20231123_094610/20231123_094610_pre.csv",
]

RANDOM_STATE = 42
TARGET = "risk"
GROUP = "trip_id"

RISK_LABELS = ["Low", "Medium", "High", "Very High"]  # target 0..3

# The 14 signals used by the dataset authors (vehicle, driver, weather, road context).
RAW_FEATURES = [
    "observation_hour", "speed", "rpm", "acceleration", "throttle_position",
    "engine_temperature", "engine_load_value", "heart_rate", "current_weather",
    "visibility", "precipitation", "accidents_onsite", "design_speed", "accidents_time",
]
# Behavioural telematics features computed only from the PAST of each trip (causal windows).
ENGINEERED_FEATURES = [
    "speed_ratio", "over_limit_kmh", "is_night",
    "speed_mean_30s", "speed_std_30s", "speed_max_30s",
    "accel_std_30s", "harsh_accel_30s", "harsh_brake_30s",
    "throttle_mean_30s", "rpm_std_30s", "speeding_share_60s", "hr_delta",
]
FEATURES = RAW_FEATURES + ENGINEERED_FEATURES

HARSH_ACCEL_MS2 = 1.5   # ~3 standard deviations of acceleration in the data
HARSH_BRAKE_MS2 = -1.5

# Cost of predicting class j when the truth is class i (rows = truth).
# Under-estimating risk is penalised more than over-estimating it: a missed very-high-risk driver
# is under-priced and receives no safety intervention, while an over-estimate only triggers a review.
COST_MATRIX = [
    [0, 1, 2, 3],
    [3, 0, 1, 2],
    [6, 3, 0, 1],
    [9, 6, 3, 0],
]
