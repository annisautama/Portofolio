"""Physics-informed feature engineering.

The features mirror the documented failure mechanisms of milling machines:
- Heat dissipation failure depends on the gap between process and air temperature.
- Power failure depends on mechanical power = torque x angular velocity.
- Overstrain failure depends on tool wear x torque, with a limit that varies by product type.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Nominal overstrain limit [min*Nm] per product quality variant (AI4I documentation).
OVERSTRAIN_LIMIT = {"L": 11_000, "M": 12_000, "H": 13_000}


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with engineered features appended."""
    out = df.copy()
    out["temp_diff_k"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    angular_velocity = out["Rotational speed [rpm]"] * 2 * np.pi / 60
    out["power_w"] = out["Torque [Nm]"] * angular_velocity
    out["strain_min_nm"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    limit = out["Type"].map(OVERSTRAIN_LIMIT).astype(float)
    out["strain_ratio"] = out["strain_min_nm"] / limit
    return out
