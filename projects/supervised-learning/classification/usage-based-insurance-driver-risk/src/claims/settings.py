"""Configuration for the claims-based pricing study (Part 2)."""
from src import config

DATA_URL = "https://www2.math.uconn.edu/~valdez/telematics_syn-032021.csv"
DATA_SHA256 = "558a9f7a5d1833a153dcc5f3c32218a4882ead6f3ecaca3338b3cbf4b13610c4"
RAW_PATH = config.PROJECT_ROOT / "data" / "raw" / "telematics" / "telematics_syn-032021.csv"

FREQ_MODEL_PATH = config.MODELS_DIR / "claims_frequency.joblib"
TARIFF_CARD_PATH = config.MODELS_DIR / "telematics_tariff_card.json"
METRICS_PATH = config.REPORTS_DIR / "pricing_metrics.json"

RANDOM_STATE = config.RANDOM_STATE
TEST_SIZE = 0.20         # share of policies held out in the random-split comparison
VALID_SIZE = 0.20        # share of the training policies used for early stopping and the balance correction
# The portfolio was generated with SMOTE, which places synthetic claimants next to each other in feature space.
# A random split leaks those neighbourhoods into the test set, so evaluation is grouped by feature-space cluster.
N_CLUSTERS = 1000
N_FOLDS = 5
MILES_TO_KM = 1.609344

# ----------------------------------------------------------------------------- feature groups
CATEGORICAL = ["insured_sex", "marital", "car_use", "region", "territory"]

# What a motor insurer knows today, before any telematics.
TRADITIONAL = ["insured_sex", "marital", "car_use", "region", "territory",
               "insured_age", "car_age", "credit_score", "annual_miles_drive", "years_noclaims"]

# Pay-as-you-drive: how much and when the car is used.
USAGE = ["total_miles_driven", "annual_pct_driven", "avgdays_week",
         "pct_drive_mon", "pct_drive_tue", "pct_drive_wed", "pct_drive_thr", "pct_drive_fri",
         "pct_drive_sat", "pct_drive_sun", "pct_drive_wkend",
         "pct_drive_2hrs", "pct_drive_3hrs", "pct_drive_4hrs",
         "pct_drive_rush_am", "pct_drive_rush_pm"]

# Pay-how-you-drive: near-miss events per 1,000 miles (harsh acceleration / braking at 6-14 mph/s, turns).
HARSH = [f"{k}_{t}miles" for k in ("accel", "brake") for t in ("06", "08", "09", "11", "12", "14")]
TURNS = [f"{s}_turn_intensity{t}" for s in ("left", "right") for t in ("08", "09", "10", "11", "12")]
BEHAVIOUR = HARSH + TURNS

FEATURE_SETS = {
    "traditional": TRADITIONAL,
    "+ usage (PAYD)": TRADITIONAL + USAGE,
    "+ behaviour (PHYD)": TRADITIONAL + USAGE + BEHAVIOUR,
}
# What an Indonesian insurer could realistically collect: no bureau credit score.
INDONESIA_FEASIBLE = [c for c in TRADITIONAL + USAGE + BEHAVIOUR if c != "credit_score"]

# Interpretable telematics GLM (Guillen-style near-miss pricing). Transformed columns are built in features.py.
GLM_TRADITIONAL = ("C(insured_sex) + C(marital) + C(car_use) + C(region) + age_band + car_age + credit_score"
                   " + log_annual_miles_drive + years_noclaims")
GLM_TELEMATICS = GLM_TRADITIONAL + (" + log_total_miles_driven + annual_pct_driven + pct_drive_rush_am"
                                    " + pct_drive_rush_pm + pct_drive_wkend + log_brake_08miles + log_accel_08miles")

LGBM_PARAMS = dict(learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.8, reg_lambda=1.0, n_estimators=6000, verbose=-1)

# ----------------------------------------------------------------------------- Indonesia business case
# OJK sets a lower and an upper premium rate per vehicle category and region (SEOJK 6/SEOJK.05/2017, Lampiran IV).
# Example band reported for one category/region (comprehensive cover): 3.82 % - 4.20 % of the vehicle price.
# Verify the band for the exact category and wilayah against the regulation before any real use.
OJK_BAND = (0.0382, 0.0420)
EXAMPLE_SUM_INSURED_IDR = 200_000_000
# Market context (AAUI via Bisnis.com / Investor Trust): motor premium 2024 = Rp 20.14 T;
# Q3-2025 YTD motor premium Rp 14.11 T vs claims Rp 5.63 T (≈ 40 %).
MARKET_MOTOR_PREMIUM_2024_IDR = 20.14e12
MARKET_CLAIMS_RATIO = 5.63 / 14.11
