"""The external benchmark pipeline on a small simulated portfolio with freMTPL2's columns."""

import numpy as np
import pandas as pd
import pytest

from src import benchmark as bench
from src import metrics as mtr


@pytest.fixture(scope="module")
def fake():
    rng = np.random.default_rng(0)
    n = 6000
    df = pd.DataFrame(
        {
            "Area": rng.choice(list("ABCDEF"), n),
            "VehPower": rng.integers(4, 15, n),
            "VehAge": rng.integers(0, 20, n),
            "DrivAge": rng.integers(18, 90, n),
            "BonusMalus": rng.choice([50, 50, 50, 60, 80, 100, 150, 200], n),
            "VehBrand": rng.choice(["B1", "B2", "B12"], n),
            "VehGas": rng.choice(["Diesel", "Regular"], n),
            "Density": rng.integers(1, 20000, n),
            "Region": rng.choice(["R11", "R24", "R82"], n),
            "Exposure": rng.uniform(0.1, 1, n),
        }
    )
    lam = 0.08 * np.exp(0.015 * (df.BonusMalus.clip(upper=150) - 50))
    df["ClaimNb"] = rng.poisson(lam * df.Exposure).astype(float)
    return df


def test_duplicate_groups_share_ids(fake):
    d = pd.concat([fake.head(5), fake.head(5)], ignore_index=True)
    g = bench.duplicate_groups(d)
    assert (g[:5] == g[5:]).all() and len(set(g)) == 5


def test_glm_recovers_bonus_malus_effect(fake):
    res = bench.fit_glm(fake)
    assert abs(res.params["bonus_malus"] - 0.015) < 0.006


def test_lgbm_is_balanced_and_ranks(fake):
    g = bench.duplicate_groups(fake)
    predict, _ = bench.fit_lgbm(fake, g)
    rate = predict(fake)
    assert abs(np.sum(rate * fake.Exposure) / fake.ClaimNb.sum() - 1) < 0.15
    assert mtr.gini(fake.ClaimNb, fake.Exposure, rate) > 0.1
