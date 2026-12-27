"""Download both datasets: POLIDriving (Part 1, pinned commit) and the telematics portfolio (Part 2, checksum).

Usage (from the project root):  python scripts/download_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.claims import data as claims_data, settings as claims_settings  # noqa: E402
from src.data_loader import download  # noqa: E402

if __name__ == "__main__":
    download()
    print(f"Part 1: downloaded {len(config.SOURCE_FILES)} POLIDriving files to {config.RAW_DIR}")
    claims_data.download()
    print(f"Part 2: telematics portfolio verified at {claims_settings.RAW_PATH}")
