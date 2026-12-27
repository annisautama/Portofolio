"""Download, verify and load the synthetic telematics portfolio (So, Boucher & Valdez, Risks
9(4):58, 2021)."""

from __future__ import annotations

import hashlib
import urllib.request

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

from src import settings as cfg


def download(force: bool = False) -> None:
    """Fetch the CSV from the authors' page and check it is byte-identical to the file used in this
    study."""
    dest = cfg.RAW_PATH
    if dest.exists() and not force:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(cfg.DATA_URL, dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if digest != cfg.DATA_SHA256:
        raise ValueError(f"checksum mismatch for {dest.name}: {digest}")


def tidy_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.replace(".", "_").replace(" ", "_").lower() for c in df.columns]
    return df


def load_policies() -> pd.DataFrame:
    """One row per policy, with exposure (years), claim count, claim amount and quality flags."""
    df = tidy_columns(pd.read_csv(cfg.RAW_PATH))
    df.insert(0, "policy_id", np.arange(len(df)))
    df["exposure"] = df["duration"] / 365.25
    df["territory"] = df["territory"].astype(str)
    # Quality flags (see notebook 01).
    df["claim_without_amount"] = (df["nb_claim"] > 0) & (df["amt_claim"] <= 0)
    df["event_rate_capped"] = (df[cfg.HARSH] >= 621).any(
        axis=1
    )  # rates per 1,000 miles hit a ceiling at 621
    df["severity"] = np.where(
        (df["nb_claim"] > 0) & (df["amt_claim"] > 0),
        df["amt_claim"] / df["nb_claim"].clip(lower=1),
        np.nan,
    )
    return df


def split(df: pd.DataFrame):
    """Policy-level train / valid / test split, stratified on 'had a claim'. Test is never used for
    choices."""
    has_claim = (df["nb_claim"] > 0).astype(int)
    train_full, test = train_test_split(
        df, test_size=cfg.TEST_SIZE, random_state=cfg.RANDOM_STATE, stratify=has_claim
    )
    train, valid = train_test_split(
        train_full,
        test_size=cfg.VALID_SIZE,
        random_state=cfg.RANDOM_STATE,
        stratify=(train_full["nb_claim"] > 0).astype(int),
    )
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


def numeric_matrix(df: pd.DataFrame) -> np.ndarray:
    """Standardised numeric rating and telematics features, heavy tails log-transformed."""
    cols = [c for c in cfg.TRADITIONAL + cfg.USAGE + cfg.BEHAVIOUR if c not in cfg.CATEGORICAL]
    x = df[cols].astype(float).copy()
    for c in cfg.HARSH + cfg.TURNS + ["total_miles_driven", "annual_miles_drive"]:
        x[c] = np.log1p(x[c].clip(lower=0))
    return StandardScaler().fit_transform(x)


def assign_clusters(df: pd.DataFrame, k: int = cfg.N_CLUSTERS) -> np.ndarray:
    """Feature-space clusters (no labels used). Policies in one cluster are always on the same side
    of a split."""
    return MiniBatchKMeans(
        k, random_state=cfg.RANDOM_STATE, batch_size=4096, n_init=3
    ).fit_predict(numeric_matrix(df))


def grouped_folds(df: pd.DataFrame, groups, n_folds: int = cfg.N_FOLDS):
    """Outer cross-validation folds that never split a cluster."""
    return list(
        GroupKFold(n_splits=n_folds, shuffle=True, random_state=cfg.RANDOM_STATE).split(
            df, groups=groups
        )
    )


def inner_split(df: pd.DataFrame, groups, valid_size: float = cfg.VALID_SIZE):
    """Train / validation split inside the training folds, also by cluster."""
    tr, va = next(
        GroupShuffleSplit(1, test_size=valid_size, random_state=cfg.RANDOM_STATE).split(
            df, groups=groups
        )
    )
    return df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True)
