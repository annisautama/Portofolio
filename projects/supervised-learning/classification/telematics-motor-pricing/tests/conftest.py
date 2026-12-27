import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def portfolio():
    """3,000 synthetic policies whose claim rate rises with harsh braking and mileage."""
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame(
        {
            "insured_sex": rng.choice(["Male", "Female"], n),
            "marital": rng.choice(["Married", "Single"], n),
            "car_use": rng.choice(["Commute", "Private", "Commercial"], n),
            "region": rng.choice(["Urban", "Rural"], n),
            "territory": rng.choice(["11", "22", "33"], n).astype(str),
            "insured_age": rng.integers(18, 80, n),
            "car_age": rng.integers(0, 15, n),
            "credit_score": rng.integers(500, 900, n),
            "annual_miles_drive": rng.uniform(3000, 20000, n),
            "years_noclaims": rng.integers(0, 50, n),
            "total_miles_driven": rng.uniform(100, 15000, n),
            "annual_pct_driven": rng.uniform(0.1, 1, n),
            "pct_drive_rush_am": rng.uniform(0, 0.3, n),
            "pct_drive_rush_pm": rng.uniform(0, 0.3, n),
            "pct_drive_wkend": rng.uniform(0.1, 0.4, n),
            "brake_08miles": rng.poisson(6, n),
            "accel_08miles": rng.poisson(3, n),
            "exposure": rng.uniform(0.3, 1.0, n),
        }
    )
    lam = np.exp(-4 + 0.5 * np.log1p(df.brake_08miles) + 0.3 * np.log1p(df.total_miles_driven) - 2)
    df["nb_claim"] = rng.poisson(lam * df.exposure)
    df["amt_claim"] = df.nb_claim * rng.gamma(2, 1500, n)
    df["severity"] = np.where(df.nb_claim > 0, df.amt_claim / df.nb_claim.clip(lower=1), np.nan)
    return df
