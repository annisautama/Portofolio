"""Central configuration: paths, workloads, pricing events, splits and business assumptions."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "cloud_usage.csv"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
FORECASTER_PATH = MODELS_DIR / "forecaster.joblib"
ANOMALY_PATH = MODELS_DIR / "anomaly_detector.joblib"
MLFLOW_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
MLFLOW_EXPERIMENT = "cloud-cost-forecasting"

RANDOM_STATE = 42
START_DATE = "2022-01-01"
END_DATE = "2024-12-31"

# Time-based split. Everything after TRAIN_END is touched once, in the final evaluation.
TRAIN_END = "2024-06-30"
TEST_START = "2024-07-01"
# Rolling-origin backtest inside the training period: one origin per month.
BACKTEST_START = "2023-07-01"

TARGET = "daily_cloud_cost"
SERIES = "workload"
DATE = "date"
HORIZONS = [1, 7, 30]

# On-demand hourly prices (USD, us-east-1 list prices, rounded) and workload profiles.
WORKLOADS = {
    "web-api":         dict(workload_type="web_api",        instance_type="m6i.xlarge",  price=0.192, base=120, growth=0.35, weekend=0.80, egress_per_inst=25.0, storage_tb=40),
    "streaming":       dict(workload_type="streaming",      instance_type="m6i.2xlarge", price=0.384, base=40,  growth=0.30, weekend=0.95, egress_per_inst=40.0, storage_tb=60),
    "data-warehouse":  dict(workload_type="data_warehouse", instance_type="r6i.2xlarge", price=0.504, base=30,  growth=0.25, weekend=0.60, egress_per_inst=8.0,  storage_tb=220),
    "batch-etl":       dict(workload_type="batch_etl",      instance_type="c6i.2xlarge", price=0.340, base=50,  growth=0.20, weekend=1.00, egress_per_inst=4.0,  storage_tb=120),
    "ml-training":     dict(workload_type="ml_training",    instance_type="p3.2xlarge",  price=3.060, base=8,   growth=0.50, weekend=1.00, egress_per_inst=10.0, storage_tb=80),
    "dev-test":        dict(workload_type="dev_test",       instance_type="t3.large",    price=0.0832, base=150, growth=0.15, weekend=0.70, egress_per_inst=1.0, storage_tb=30),
    "ci-cd":           dict(workload_type="ci_cd",          instance_type="c6i.xlarge",  price=0.170, base=40,  growth=0.20, weekend=0.30, egress_per_inst=3.0,  storage_tb=15),
    "storage-archive": dict(workload_type="storage",        instance_type="t3.medium",   price=0.0416, base=4,  growth=0.10, weekend=1.00, egress_per_inst=50.0, storage_tb=900),
}

STORAGE_PRICE_GB_MONTH = 0.023
EGRESS_PRICE_GB = 0.09

# Known-in-advance pricing events (contract and migration schedules are known before they happen).
SAVINGS_PLAN_START = "2023-07-01"
SAVINGS_PLAN_DISCOUNT = 0.25
SAVINGS_PLAN_WORKLOADS = ["web-api", "streaming", "data-warehouse", "batch-etl"]
STORAGE_TIERING_START = "2024-01-15"     # storage-archive moves to an infrequent-access tier
STORAGE_TIERING_PRICE = 0.0125
GPU_MIGRATION_START = "2024-03-01"       # ml-training moves from p3.2xlarge to g5.2xlarge
GPU_MIGRATION_PRICE = 1.212
GPU_MIGRATION_SCALE = 1.6                # more, cheaper instances for the same work
# Unannounced operational change: nightly / weekend auto-shutdown for dev-test.
DEV_AUTOSHUTDOWN_START = "2023-03-01"

USAGE_COLUMNS = ["cpu_utilization", "memory_utilization", "storage_gb", "network_gb",
                 "instance_count", "deployment_count"]
COST_COMPONENTS = ["compute_cost", "storage_cost", "network_cost", "other_cost"]

# Prediction intervals and anomaly alerts.
INTERVAL_LEVEL = 0.90
ANOMALY_LEVEL = 0.99
