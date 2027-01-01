import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def features():
    from src.features import build_zone_features
    from src.preprocessing import load
    return build_zone_features(load("zone_hour"), load("od_month"))
