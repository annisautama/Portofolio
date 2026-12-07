"""Load, validate and clean the daily billing export."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def load_raw(path=config.RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=[config.DATE], keep_default_na=False,
                       na_values={c: ["", "NaN", "nan"] for c in config.USAGE_COLUMNS})


def validate(df: pd.DataFrame) -> dict:
    """Data contract checks. Returns a report; nothing is modified."""
    key = [config.SERIES, config.DATE]
    report = {
        "rows": int(len(df)),
        "workloads": int(df[config.SERIES].nunique()),
        "first_date": str(df[config.DATE].min().date()),
        "last_date": str(df[config.DATE].max().date()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_keys": int(df.duplicated(key).sum()),
        "missing_values": {c: int(v) for c, v in df.isna().sum().items() if v > 0},
        "negative_costs": int((df[config.COST_COMPONENTS + [config.TARGET]] < 0).sum().sum()),
        "component_sum_mismatch": int((df[config.COST_COMPONENTS].sum(axis=1) - df[config.TARGET]).abs().gt(0.05).sum()),
    }
    expected = pd.date_range(df[config.DATE].min(), df[config.DATE].max(), freq="D")
    gaps = {w: int(len(expected.difference(g[config.DATE]))) for w, g in df.groupby(config.SERIES)}
    report["missing_days"] = {w: v for w, v in gaps.items() if v}
    return report


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop re-ingested rows and fill short gaps in usage metrics (time-linear, within a workload)."""
    out = (df.drop_duplicates([config.SERIES, config.DATE], keep="last")
             .sort_values([config.SERIES, config.DATE]).reset_index(drop=True))
    for c in ["cpu_utilization", "memory_utilization", "network_gb"]:
        out[c] = out.groupby(config.SERIES)[c].transform(lambda s: s.interpolate(limit=3, limit_direction="both"))
    out["anomaly_type"] = out["anomaly_type"].replace("", np.nan)
    out["event_id"] = out["event_id"].replace("", np.nan)
    return out


def load_clean() -> pd.DataFrame:
    return clean(load_raw())


def total_series(df: pd.DataFrame, col: str = config.TARGET) -> pd.Series:
    return df.groupby(config.DATE)[col].sum()
