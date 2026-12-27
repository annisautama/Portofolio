"""Model inputs: transformed columns for the GLMs, categorical typing for LightGBM."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import settings as cfg

AGE_BINS = [0, 25, 35, 50, 65, 120]
AGE_LABELS = ["16-25", "26-35", "36-50", "51-65", "66+"]
LOG_COLUMNS = ["annual_miles_drive", "total_miles_driven"] + cfg.HARSH + cfg.TURNS


def add_glm_columns(df: pd.DataFrame) -> pd.DataFrame:
    """log1p of heavy-tailed counts and distances, an age band, and the log-exposure offset."""
    out = df.copy()
    for c in LOG_COLUMNS:
        if c in out:
            out[f"log_{c}"] = np.log1p(out[c].clip(lower=0))
    if "insured_age" in out:
        out["age_band"] = pd.Categorical(
            pd.cut(out["insured_age"], AGE_BINS, labels=AGE_LABELS), categories=AGE_LABELS
        )
        out["age_band"] = out["age_band"].cat.reorder_categories(
            ["36-50", "16-25", "26-35", "51-65", "66+"]
        )
    if "exposure" in out:
        out["log_exposure"] = np.log(out["exposure"])
    return out


def lgbm_frame(
    df: pd.DataFrame, features: list[str], categories: dict | None = None
) -> pd.DataFrame:
    """Feature matrix for LightGBM with fixed category levels (taken from training data)."""
    x = df[features].copy()
    for c in cfg.CATEGORICAL:
        if c in x:
            levels = (categories or {}).get(c)
            x[c] = pd.Categorical(x[c].astype(str), categories=levels)
    return x


def category_levels(df: pd.DataFrame) -> dict:
    return {c: sorted(df[c].astype(str).unique()) for c in cfg.CATEGORICAL if c in df}
