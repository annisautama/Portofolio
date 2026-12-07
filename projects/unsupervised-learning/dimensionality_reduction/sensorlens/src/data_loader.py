"""Download and parse the UCI Gas Sensor Array Drift dataset (Vergara et al., 2012; DOI 10.24432/C5MK6M).

Each line of ``batchN.dat`` is in libsvm format::

    <gas>;<concentration ppmv> 1:<feature 1> 2:<feature 2> ... 128:<feature 128>
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def download(dest: Path = config.RAW_DIR, url: str = config.UCI_URL) -> list[Path]:
    """Download the zip from UCI and extract ``batch1.dat`` ... ``batch10.dat`` into ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    files = [dest / f"batch{b}.dat" for b in range(1, config.N_BATCHES + 1)]
    if all(f.exists() for f in files):
        return files
    with urllib.request.urlopen(url, timeout=120) as r:
        payload = r.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        for name in z.namelist():
            base = Path(name).name
            if base.startswith("batch") and base.endswith(".dat"):
                (dest / base).write_bytes(z.read(name))
    missing = [f for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"Archive did not contain {missing}")
    return files


def parse_line(line: str) -> tuple[int, float, np.ndarray]:
    head, *pairs = line.split()
    gas, conc = head.split(";")
    values = np.full(len(config.FEATURE_NAMES), np.nan)
    for p in pairs:
        idx, val = p.split(":")
        values[int(idx) - 1] = float(val)
    return int(gas), float(conc), values


def parse_batch_file(path: Path, batch: int) -> pd.DataFrame:
    gas, conc, rows = [], [], []
    with open(path) as fh:
        for line in fh:
            if line.strip():
                g, c, v = parse_line(line)
                gas.append(g); conc.append(c); rows.append(v)
    df = pd.DataFrame(np.vstack(rows), columns=config.FEATURE_NAMES)
    df.insert(0, "concentration", conc)
    df.insert(0, "gas_id", gas)
    df.insert(0, "batch", batch)
    df.insert(1, "order_in_batch", np.arange(len(df)))
    return df


def build_dataset(raw_dir: Path = config.RAW_DIR) -> pd.DataFrame:
    frames = [parse_batch_file(raw_dir / f"batch{b}.dat", b) for b in range(1, config.N_BATCHES + 1)]
    df = pd.concat(frames, ignore_index=True)
    df.insert(3, "gas", df["gas_id"].map(config.GASES))
    df.insert(1, "first_month", df["batch"].map(lambda b: config.BATCH_MONTHS[b][0]))
    return df


def load(rebuild: bool = False) -> pd.DataFrame:
    """Return the full dataset (13,910 rows); downloads and parses on first use."""
    if config.PROCESSED_FILE.exists() and not rebuild:
        return pd.read_parquet(config.PROCESSED_FILE)
    download()
    df = build_dataset()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.PROCESSED_FILE, index=False)
    return df


if __name__ == "__main__":
    data = load(rebuild=True)
    print(f"{len(data):,} measurements x {len(config.FEATURE_NAMES)} features -> {config.PROCESSED_FILE}")
