"""Paths, periods and constants shared by every module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TRIPS_DIR = RAW_DIR / "trips"
ZONES_RAW_DIR = RAW_DIR / "zones"
PROCESSED_DIR = DATA_DIR / "processed"
ZONES_DIR = DATA_DIR / "zones"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MAPS_DIR = OUTPUTS_DIR / "maps"
TABLES_DIR = OUTPUTS_DIR / "tables"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"

TLC_BASE_URL = "https://d37ci6vzurychx.cloudfront.net"
SERVICES = ("yellow", "green")

# Analysis year used to build zone features and fit the clustering.
ANALYSIS_MONTHS = [f"2024-{m:02d}" for m in range(1, 13)]
# Extra months used only for insights (congestion pricing started 2025-01-05).
POLICY_MONTHS = ["2025-01", "2025-02", "2025-03"]
# One month of high-volume for-hire (Uber / Lyft) trips, used only to measure how representative taxis are.
FHVHV_MONTH = "2024-10"
# Full 2024 of Uber / Lyft trips for the ride-hailing marketplace analysis (notebooks 08-10).
RIDEHAIL_MONTHS = [f"2024-{m:02d}" for m in range(1, 13)]
ALL_MONTHS = ANALYSIS_MONTHS + POLICY_MONTHS

# Data-quality rules applied to every trip.
MIN_DURATION_MIN = 1.0
MAX_DURATION_MIN = 180.0
MIN_DISTANCE_MI = 0.1
MAX_DISTANCE_MI = 100.0
MAX_SPEED_MPH = 80.0
MIN_FARE = 0.01
MAX_FARE = 1000.0
UNKNOWN_ZONES = (264, 265)          # "Unknown" / "Outside of NYC" in the TLC lookup

AIRPORT_ZONES = {1: "Newark (EWR)", 132: "JFK Airport", 138: "LaGuardia Airport"}

# Time windows (local time, hour of pickup / drop-off)
AM_PEAK = range(7, 10)              # 07:00-09:59 on weekdays
PM_PEAK = range(16, 19)             # 16:00-18:59 on weekdays
NIGHT = [22, 23, 0, 1, 2, 3, 4]     # 22:00-04:59, every day

# A zone needs at least this many yellow + green trips per day (pickups + drop-offs) in 2024 to be clustered.
MIN_DAILY_ACTIVITY = 5.0

RANDOM_STATE = 42
