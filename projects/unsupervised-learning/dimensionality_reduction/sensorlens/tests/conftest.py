import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def synthetic():
    """Small dataset with the real column layout: 3 gases, 3 batches, batch 3 shifted (drift)."""
    from src import config
    rng = np.random.default_rng(0)
    drift = rng.choice([-1.5, 1.5], size=128)      # sensor-specific drift direction for batch 3
    rows = []
    for b in (1, 2, 3):
        for g in (1, 2, 3):
            base = rng.normal(g * 2.0, 0.3, size=128)
            for _ in range(40):
                v = base + rng.normal(0, 0.2, 128) + (drift if b == 3 else 0.0)
                rows.append([b, g, 10.0, *v])
    df = pd.DataFrame(rows, columns=["batch", "gas_id", "concentration", *config.FEATURE_NAMES])
    df["gas"] = df.gas_id.map(config.GASES)
    return df
