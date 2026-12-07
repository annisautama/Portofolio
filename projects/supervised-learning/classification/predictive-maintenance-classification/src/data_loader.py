"""Dataset loading and validation."""
from __future__ import annotations

import pandas as pd

from src import config

EXPECTED_COLUMNS = (
    config.ID_COLUMNS
    + config.CATEGORICAL_FEATURES
    + config.RAW_NUMERIC_FEATURES
    + [config.TARGET]
    + config.FAILURE_MODES
)


def load_raw(path=config.DATA_RAW) -> pd.DataFrame:
    """Load the AI4I 2020 CSV (handles a UTF-8 BOM if present)."""
    return pd.read_csv(path, encoding="utf-8-sig")


def validate(df: pd.DataFrame) -> dict:
    """Run data-quality checks. Raises ValueError on a hard failure, returns a report."""
    missing_cols = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    target_values = set(df[config.TARGET].unique())
    if not target_values <= {0, 1}:
        raise ValueError(f"Target must be binary, got {target_values}")

    if not set(df["Type"].unique()) <= {"L", "M", "H"}:
        raise ValueError("Unexpected product Type values")

    # Machine failure should be the logical OR of failure modes.
    any_mode = df[config.FAILURE_MODES].max(axis=1)
    inconsistent = int((any_mode != df[config.TARGET]).sum())

    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_product_ids": int(df["Product ID"].duplicated().sum()),
        "failure_rate": float(df[config.TARGET].mean()),
        "failures": int(df[config.TARGET].sum()),
        "label_mode_inconsistencies": inconsistent,
    }
