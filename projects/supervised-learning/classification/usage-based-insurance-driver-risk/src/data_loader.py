"""Download POLIDriving and assemble a tidy, trip-indexed dataset."""
from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd

from src import config

# Labeled trips. The authors' "20240208_120000" file concatenates three trips; they are split by driver id.
COMBINED = "alonso/20240208_120000/20240208_120000"
TRIPS = {
    # trip_id: (pre file, lab file, filter on id_driver, driver name, synthetic?)
    "alonso_1": (COMBINED, 4, "alonso", False),
    "furious_1": (COMBINED, 2, "furious", True),
    "yolanda_1": (COMBINED, 5, "yolanda", False),
    "furious_2": ("furious/20240111_185718/20240111_185718", None, "furious", True),
    "andres_1": ("andres/20231222_134710/20231222_134710", None, "andres", False),
}
UNLABELED_TRIPS = {
    "alonso_2": ("alonso/20231229_151643/20231229_151643", "alonso"),
    "alonso_3": ("alonso/20240103_141959/20240103_141959", "alonso"),
    "pablo_1": ("pablo/20231123_094610/20231123_094610", "pablo"),
}


def download(force: bool = False) -> None:
    """Fetch the pinned source files from GitHub into data/raw/polidriving."""
    base = f"https://raw.githubusercontent.com/{config.SOURCE_REPO}/{config.SOURCE_COMMIT}/"
    for rel in config.SOURCE_FILES:
        dest = config.RAW_DIR / rel
        if dest.exists() and not force:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(base + rel.replace(" ", "%20"), dest)


def _read(stem: str, suffix: str) -> pd.DataFrame:
    return pd.read_csv(config.RAW_DIR / f"{stem}_{suffix}.csv", index_col=0).reset_index(drop=True)


def _standardise(df: pd.DataFrame) -> pd.DataFrame:
    """Harmonise schema differences between sessions."""
    out = df.copy()
    if "observation_hour" not in out and "time" in out:
        out["observation_hour"] = pd.to_datetime(out["time"], format="%H:%M:%S").dt.hour
    if "accidents_time" not in out:
        out["accidents_time"] = np.nan
    return out


def _feature_key(df: pd.DataFrame) -> pd.Series:
    cols = [c for c in config.RAW_FEATURES]
    return pd.Series(list(map(tuple, df[cols].astype(float).round(3).values)), index=df.index)


def find_duplicate_trips(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Pairs of trips whose raw signal streams are identical (same length and same values)."""
    sig = {}
    for trip, g in df.groupby("trip_id"):
        sig.setdefault((len(g), pd.util.hash_pandas_object(g[config.RAW_FEATURES].reset_index(drop=True)).sum()), []).append(trip)
    return [tuple(sorted(v)) for v in sig.values() if len(v) > 1]


def load_trips(drop_duplicates: bool = True) -> pd.DataFrame:
    """One row per second of driving, with trip/driver ids, raw signals, label and expert flag.

    ``furious_2`` is published as a separate synthetic trip but is an exact copy of ``yolanda_1``
    (identical signals and labels). It is dropped by default so it cannot leak across CV folds.
    """
    frames = []
    combined_pre, combined_lab = _read(COMBINED, "pre"), _read(COMBINED, "lab")
    vld = pd.read_csv(config.RAW_DIR / "labeled/20240208_120000_vld.csv", index_col=0)
    expert_keys = set(_feature_key(vld))

    for trip_id, (stem, driver_id, driver, synthetic) in TRIPS.items():
        if stem == COMBINED:
            mask = combined_pre["id_driver"] == driver_id
            pre = combined_pre[mask].reset_index(drop=True)
            label = combined_lab.loc[mask.values, "risk_level"].to_numpy()
        else:
            pre, label = _read(stem, "pre"), _read(stem, "lab")["risk_level"].to_numpy()
        pre = _standardise(pre)
        pre["risk"] = label.astype(int) - 1
        pre["expert_verified"] = _feature_key(pre).isin(expert_keys).to_numpy() if stem == COMBINED else False
        frames.append(pre.assign(trip_id=trip_id, driver=driver, synthetic=synthetic, labeled=True))

    for trip_id, (stem, driver) in UNLABELED_TRIPS.items():
        pre = _standardise(_read(stem, "pre"))
        frames.append(pre.assign(trip_id=trip_id, driver=driver, synthetic=False, labeled=False,
                                 risk=np.nan, expert_verified=False))

    df = pd.concat(frames, ignore_index=True)
    df["second"] = df.groupby("trip_id").cumcount()
    if drop_duplicates:
        for keep_trip, dup_trip in [("yolanda_1", "furious_2")]:
            df = df[df.trip_id != dup_trip]
        df = df.reset_index(drop=True)
    keep = ["trip_id", "driver", "synthetic", "labeled", "second"] + config.RAW_FEATURES + [
        "risk", "expert_verified"]
    return df[keep]


def validate(df: pd.DataFrame) -> dict:
    lab = df[df.labeled]
    return {
        "rows": int(len(df)),
        "labeled_rows": int(len(lab)),
        "trips": int(df.trip_id.nunique()),
        "labeled_trips": int(lab.trip_id.nunique()),
        "drivers_real": sorted(df.loc[~df.synthetic, "driver"].unique().tolist()),
        "expert_verified_rows": int(df.expert_verified.sum()),
        "missing_values": {c: int(v) for c, v in df[config.RAW_FEATURES].isna().sum().items() if v},
        "class_counts": {config.RISK_LABELS[int(k)]: int(v) for k, v in lab.risk.value_counts().sort_index().items()},
        "hours_of_driving": round(len(df) / 3600, 1),
    }
