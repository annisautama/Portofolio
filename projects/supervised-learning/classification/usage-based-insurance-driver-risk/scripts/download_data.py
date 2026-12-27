"""Download both datasets: the policy and claims portfolio (checksum verified) and the raw POLIDriving trips.

Usage (from the project root):  python scripts/download_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data, sensor, settings  # noqa: E402

if __name__ == "__main__":
    data.download()
    print(f"policy and claims portfolio verified at {settings.RAW_PATH}")
    sensor.download()
    print(f"raw sensor trips (POLIDriving) saved to {settings.SENSOR_DIR}")
