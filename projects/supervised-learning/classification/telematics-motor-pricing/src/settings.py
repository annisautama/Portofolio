"""Paths, data sources, rating-factor groups, GLM formulas and Indonesian market assumptions."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"  # machine-readable results written by the scripts
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OOF_PATH = PROCESSED_DIR / "oof_predictions.parquet"
RATING_TABLE_PATH = REPORTS_DIR / "rating_factor_table.csv"
DRIVER_VARIABLES_PATH = METRICS_DIR / "sensor_driver_rating_variables.csv"
RANDOM_STATE = 42

# --------------------------------------------------------------------- policy and claims portfolio
# So, Boucher & Valdez (2021), Risks 9(4):58. Downloaded from the authors' page and checked by
# checksum.

DATA_URL = "https://www2.math.uconn.edu/~valdez/telematics_syn-032021.csv"
DATA_SHA256 = "558a9f7a5d1833a153dcc5f3c32218a4882ead6f3ecaca3338b3cbf4b13610c4"
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "telematics" / "telematics_syn-032021.csv"

FREQ_MODEL_PATH = MODELS_DIR / "pricing_models.joblib"
TARIFF_CARD_PATH = MODELS_DIR / "telematics_tariff_card.json"
METRICS_PATH = METRICS_DIR / "pricing_metrics.json"

TEST_SIZE = 0.20  # share of policies held out in the random-split comparison
VALID_SIZE = (
    0.20  # share of the training policies used for early stopping and the balance correction
)
# The portfolio was generated with SMOTE, which places synthetic claimants next to each other in
# feature space. A random split leaks those neighbourhoods into the test set, so evaluation is
# grouped by feature-space cluster.
N_CLUSTERS = 1000
N_FOLDS = 5
MILES_TO_KM = 1.609344

# ---------------------------------------------------------------------------------- feature groups
CATEGORICAL = ["insured_sex", "marital", "car_use", "region", "territory"]

# What a motor insurer knows today, before any telematics.
TRADITIONAL = [
    "insured_sex",
    "marital",
    "car_use",
    "region",
    "territory",
    "insured_age",
    "car_age",
    "credit_score",
    "annual_miles_drive",
    "years_noclaims",
]

# Pay-as-you-drive: how much and when the car is used.
USAGE = [
    "total_miles_driven",
    "annual_pct_driven",
    "avgdays_week",
    "pct_drive_mon",
    "pct_drive_tue",
    "pct_drive_wed",
    "pct_drive_thr",
    "pct_drive_fri",
    "pct_drive_sat",
    "pct_drive_sun",
    "pct_drive_wkend",
    "pct_drive_2hrs",
    "pct_drive_3hrs",
    "pct_drive_4hrs",
    "pct_drive_rush_am",
    "pct_drive_rush_pm",
]

# Pay-how-you-drive: near-miss events per 1,000 miles (harsh acceleration / braking at 6-14 mph/s,
# turns).
HARSH = [f"{k}_{t}miles" for k in ("accel", "brake") for t in ("06", "08", "09", "11", "12", "14")]
TURNS = [
    f"{s}_turn_intensity{t}" for s in ("left", "right") for t in ("08", "09", "10", "11", "12")
]
BEHAVIOUR = HARSH + TURNS

FEATURE_SETS = {
    "traditional": TRADITIONAL,
    "+ usage (PAYD)": TRADITIONAL + USAGE,
    "+ behaviour (PHYD)": TRADITIONAL + USAGE + BEHAVIOUR,
}
# What an Indonesian insurer can use: no bureau credit score, and no gender (not needed, see the LR
# test).
INDONESIA_FEASIBLE = [
    c for c in TRADITIONAL + USAGE + BEHAVIOUR if c not in ("credit_score", "insured_sex")
]

# GLM formulas. Transformed columns (log_*, age_band) are built in features.py.
# - GLM_TRADITIONAL: a mature-market tariff without telematics (the benchmark).
# - GLM_TELEMATICS: the same + usage + near-miss events (replicates the published studies).
# - GLM_TARIFF: the CHAMPION, the production tariff for Indonesia: GLM_TELEMATICS without gender
#   and credit score.
GLM_TRADITIONAL = (
    "C(insured_sex) + C(marital) + C(car_use) + C(region) + age_band + car_age + credit_score"
    " + log_annual_miles_drive + years_noclaims"
)
GLM_TELEMATICS = GLM_TRADITIONAL + (
    " + log_total_miles_driven + annual_pct_driven + pct_drive_rush_am"
    " + pct_drive_rush_pm + pct_drive_wkend + log_brake_08miles + log_accel_08miles"
)
GLM_TARIFF = GLM_TELEMATICS.replace("C(insured_sex) + ", "").replace(" + credit_score", "")
SEVERITY_TRADITIONAL = GLM_TRADITIONAL
SEVERITY_TARIFF = GLM_TRADITIONAL.replace("C(insured_sex) + ", "").replace(" + credit_score", "")
# Dislocation analysis: largest premium change allowed in one renewal before rebalancing.
DISLOCATION_CAP = 0.25

LGBM_PARAMS = dict(
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_estimators=6000,
    verbose=-1,
)

# ------------------------------------------------------------------------- Indonesia business case
# OJK sets a lower and an upper premium rate per vehicle category and region (SEOJK
# 6/SEOJK.05/2017, Lampiran IV). Example band reported for one category/region (comprehensive
# cover): 3.82 % - 4.20 % of the vehicle price. Verify the band for the exact category and wilayah
# against the regulation before any real use.
OJK_BAND = (0.0382, 0.0420)
EXAMPLE_SUM_INSURED_IDR = 200_000_000
# Market context (AAUI via Bisnis.com / Investor Trust): motor premium 2024 = Rp 20.14 T;
# Q3-2025 YTD motor premium Rp 14.11 T vs claims Rp 5.63 T (≈ 40 %).
MARKET_MOTOR_PREMIUM_2024_IDR = 20.14e12
MARKET_CLAIMS_RATIO = 5.63 / 14.11

# ------------------------------------------------------------------- raw sensor data (POLIDriving)
# Marcillo et al. (2024), Applied Sciences 14(14):6300: 1 Hz OBD-II + GPS trips in Quito, pinned to
# one commit. Used to show how a rating variable (harsh brakes per 1,000 km) is produced from raw
# signals.
SENSOR_REPO = "laboratorioAI/polidriving_dataset"
SENSOR_COMMIT = "b8037b496742dca139931cc91082dce14ce92df5"
SENSOR_DIR = PROJECT_ROOT / "data" / "raw" / "polidriving"
# Real drivers only; "furious" is a synthetic aggressive driver and is left out.
SENSOR_TRIPS = {
    # trip_id: (file stem, id_driver filter inside a combined file or None, driver, date)
    "alonso_1": ("alonso/20240208_120000/20240208_120000", 4, "alonso", "2024-02-08"),
    "yolanda_1": ("alonso/20240208_120000/20240208_120000", 5, "yolanda", "2024-02-08"),
    "andres_1": ("andres/20231222_134710/20231222_134710", None, "andres", "2023-12-22"),
    "alonso_2": ("alonso/20231229_151643/20231229_151643", None, "alonso", "2023-12-29"),
    "alonso_3": ("alonso/20240103_141959/20240103_141959", None, "alonso", "2024-01-03"),
    "pablo_1": ("pablo/20231123_094610/20231123_094610", None, "pablo", "2023-11-23"),
}
# Same event definition as the portfolio's brake_08miles / accel_08miles: a speed change of 8 mph
# (12.9 km/h) within one second.
HARSH_KMH_PER_S = 8 * MILES_TO_KM
RUSH_AM_HOURS, RUSH_PM_HOURS = (7, 8), (16, 17)  # 07:00-09:00 and 16:00-18:00

# --------------------------------------------------------------- external benchmark on real claims
# freMTPL2freq: French motor third-party liability portfolio (CASdatasets, Dutang & Charpentier),
# the standard public benchmark of actuarial machine learning (e.g. Noll, Salzmann & Wüthrich,
# 2018; Wüthrich & Merz, 2023). Downloaded from OpenML (data id 41214); scikit-learn verifies the
# file's MD5 checksum on download.
BENCH_OPENML_ID = 41214
BENCH_DIR = PROJECT_ROOT / "data" / "raw" / "fremtpl2"
BENCH_PATH = BENCH_DIR / "freMTPL2freq.parquet"
BENCH_METRICS_PATH = METRICS_DIR / "benchmark_fremtpl2.json"
BENCH_OOF_PATH = PROCESSED_DIR / "benchmark_oof_predictions.parquet"
LITERATURE_METRICS_PATH = METRICS_DIR / "literature_methods.json"

# ------------------------------------------------------- regional benchmarks (closer to Indonesia)
# Real policy-level data from CASdatasets (Dutang & Charpentier), pinned to one commit and checked
# by SHA-256:
# - swmotorcycle: Swedish motorcycle insurance, Wasa 1994-1998, partial casco (theft, fire), 64,548
#   policies (Ohlsson & Johansson, 2010). Motorcycles are most Indonesian vehicles, and Indonesian
#   motorcycle cover is often total-loss-only with theft as the main peril.
# - sgautonb: Singapore motor insurance, General Insurance Association of Singapore, 1993, 7,483
#   policies, with a No Claims Discount (Frees & Valdez, 2008; Frees, 2010). The closest public
#   portfolio to Indonesia.
CAS_COMMIT = "a609b07b3a72acde087e2aba54544f5ad30fbb79"
CAS_URL = "https://raw.githubusercontent.com/dutangc/CASdatasets/{commit}/data/{name}.rda"
REGIONAL_DIR = PROJECT_ROOT / "data" / "raw" / "regional"
REGIONAL_SHA256 = {
    "swmotorcycle": "9f3bc75279e9dd6fac607d03e7fb052197142614067b996be1052c17a1f54d2d",
    "sgautonb": "5fd69f20036b8f7706877ff73dd5093235410c3fe5eb750d75047eb779facba3",
}
REGIONAL_METRICS_PATH = METRICS_DIR / "regional_benchmarks.json"

# ------------------------------------------------------------------ leakage and overfitting checks
LEAKAGE_METRICS_PATH = METRICS_DIR / "leakage_checks.json"
# Coarser clusters put more distance between training and test policies.
LEAKAGE_CLUSTER_COUNTS = [1000, 250, 50]
LEAKAGE_CRASH_EVENTS = [1, 2]  # harsh brakes per claim that a crash itself may have recorded
