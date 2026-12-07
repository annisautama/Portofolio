import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402


@pytest.fixture
def synthetic_trip():
    """A 120-second synthetic trip with every raw POLIDriving signal."""
    n = 120
    rng = np.random.RandomState(0)
    df = pd.DataFrame({c: rng.uniform(0, 1, n) for c in config.RAW_FEATURES})
    df["speed"] = np.linspace(20, 100, n)
    df["design_speed"] = 70.0
    df["acceleration"] = rng.normal(0, 0.5, n)
    df["heart_rate"] = np.linspace(70, 100, n)
    df["observation_hour"] = 19
    return df.assign(trip_id="t1", driver="d1", second=np.arange(n), labeled=True, risk=0, synthetic=False,
                     expert_verified=False)
