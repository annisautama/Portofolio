"""Download the datasets: the policy and claims portfolio (checksum verified), the raw POLIDriving
trips and the
freMTPL2 real-claims benchmark (MD5 verified by scikit-learn) and the regional benchmarks (SHA-256
verified).

Usage (from the project root):  python scripts/download_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import benchmark, data, regional, sensor, settings  # noqa: E402

if __name__ == "__main__":
    data.download()
    print(f"policy and claims portfolio verified at {settings.RAW_PATH}")
    sensor.download()
    print(f"raw sensor trips (POLIDriving) saved to {settings.SENSOR_DIR}")
    benchmark.download()
    print(f"real-claims benchmark (freMTPL2freq) saved to {settings.BENCH_PATH}")
    regional.download()
    print(f"regional benchmarks (Swedish motorcycles, Singapore) saved to {settings.REGIONAL_DIR}")
