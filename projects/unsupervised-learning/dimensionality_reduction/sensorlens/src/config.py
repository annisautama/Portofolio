"""Paths, dataset constants and experiment settings shared by every module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_FILE = PROCESSED_DIR / "gas_sensor_drift.parquet"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

UCI_URL = ("https://archive.ics.uci.edu/static/public/270/"
           "gas+sensor+array+drift+dataset+at+different+concentrations.zip")
N_BATCHES = 10

GASES = {1: "Ethanol", 2: "Ethylene", 3: "Ammonia", 4: "Acetaldehyde", 5: "Acetone", 6: "Toluene"}
GAS_COLORS = {"Ethanol": "#1f77b4", "Ethylene": "#ff7f0e", "Ammonia": "#2ca02c",
              "Acetaldehyde": "#d62728", "Acetone": "#9467bd", "Toluene": "#8c564b"}

# Months of collection per batch (UCI dataset description, Vergara et al. 2012).
BATCH_MONTHS = {1: (1, 2), 2: (3, 4, 8, 9, 10), 3: (11, 12, 13), 4: (14, 15), 5: (16,),
                6: (17, 18, 19, 20), 7: (21,), 8: (22, 23), 9: (24, 30), 10: (36,)}

N_SENSORS = 16
# Eight features per sensor (Vergara et al. 2012): steady-state resistance change, its normalised version,
# and exponential moving averages of the rising (adsorption) and decaying (desorption) transient.
FEATURE_TYPES = ["dR", "dR_norm", "ema_rise_0.001", "ema_rise_0.01", "ema_rise_0.1",
                 "ema_decay_0.001", "ema_decay_0.01", "ema_decay_0.1"]
FEATURE_NAMES = [f"s{s:02d}_{t}" for s in range(1, N_SENSORS + 1) for t in FEATURE_TYPES]

# Experiment design (fixed before modelling).
REFERENCE_BATCHES = (1, 2)            # months 1-10: the "calibration period" a deployed model is trained on
DEPLOYMENT_BATCHES = tuple(range(3, N_BATCHES + 1))
LATENT_DIM = 8                        # common bottleneck for the PCA / UMAP / autoencoder comparison
RANDOM_STATE = 42
