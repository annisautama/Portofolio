"""Download the POLIDriving source files used by this project (pinned commit).

Usage (from the project root):  python scripts/download_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data_loader import download  # noqa: E402

if __name__ == "__main__":
    download()
    print(f"Downloaded {len(config.SOURCE_FILES)} files to {config.RAW_DIR}")
