import numpy as np
import pandas as pd

from src import config
from src.features import add_engineered_features
from src.preprocessing import prepare_xy


def _row(**kw):
    base = {"Type": "L", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500, "Torque [Nm]": 40.0, "Tool wear [min]": 100}
    base.update(kw)
    return pd.DataFrame([base])


def test_engineered_values():
    out = add_engineered_features(_row()).iloc[0]
    assert out["temp_diff_k"] == 10.0
    assert np.isclose(out["power_w"], 40.0 * 1500 * 2 * np.pi / 60)
    assert out["strain_min_nm"] == 4000
    assert np.isclose(out["strain_ratio"], 4000 / 11_000)


def test_strain_limit_depends_on_type():
    low = add_engineered_features(_row(Type="L"))["strain_ratio"].iloc[0]
    high = add_engineered_features(_row(Type="H"))["strain_ratio"].iloc[0]
    assert low > high


def test_input_not_mutated():
    df = _row()
    add_engineered_features(df)
    assert "power_w" not in df.columns


def test_no_leakage_columns_in_features():
    from src.data_loader import load_raw
    X, _ = prepare_xy(load_raw())
    assert not set(config.FAILURE_MODES + config.ID_COLUMNS) & set(X.columns)
