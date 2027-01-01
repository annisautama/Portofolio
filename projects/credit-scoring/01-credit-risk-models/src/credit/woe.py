"""Weight-of-evidence binning with monotonic merging, the classic input to a credit scorecard."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

EPS = 0.5  # added to good and bad counts so an empty cell does not give an infinite WoE


@dataclass
class Binning:
    edges: np.ndarray  # interior cut points; bin i is (edges[i-1], edges[i]]
    woe: np.ndarray
    iv: float
    bad_rate: np.ndarray
    count: np.ndarray

    def transform(self, x) -> np.ndarray:
        return self.woe[np.searchsorted(self.edges, np.asarray(x, float), side="left")]


def _stats(bins, y, k):
    n = np.bincount(bins, minlength=k).astype(float)
    bad = np.bincount(bins, weights=y, minlength=k).astype(float)
    good = n - bad
    dist_good = (good + EPS) / (good.sum() + EPS * k)
    dist_bad = (bad + EPS) / (bad.sum() + EPS * k)
    woe = np.log(dist_good / dist_bad)
    iv = float(((dist_good - dist_bad) * woe).sum())
    return woe, iv, bad / np.maximum(n, 1), n


def fit(x, y, max_bins: int = 8, min_share: float = 0.05) -> Binning:
    """Quantile bins, then merge neighbours until bad rates are monotonic and each bin holds min_share of rows."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    values = np.unique(x)
    if len(values) <= 12:  # discrete: one candidate bin per value
        edges = values[:-1]
    else:
        edges = np.unique(np.quantile(x, np.linspace(0, 1, max_bins + 1)[1:-1]))
    while True:
        bins = np.searchsorted(edges, x, side="left")
        woe, iv, br, n = _stats(bins, y, len(edges) + 1)
        if len(edges) == 0:
            break
        small = n / len(x) < min_share
        diffs = np.diff(br)
        direction = np.sign(np.corrcoef(np.arange(len(br)), br)[0, 1]) if len(br) > 2 else 1.0
        violations = np.where(np.sign(diffs) == -direction)[0] if direction != 0 else np.array([], int)
        if small.any():
            i = int(np.argmax(small))
            drop = i - 1 if i == len(edges) else i  # merge with the right neighbour, the last with the left
        elif len(violations):
            drop = int(violations[np.argmin(np.abs(diffs[violations]))])
        else:
            break
        edges = np.delete(edges, drop)
    return Binning(edges, woe, iv, br, n)


def fit_all(X: pd.DataFrame, y, **kw) -> dict:
    return {c: fit(X[c], y, **kw) for c in X.columns}


def transform_all(X: pd.DataFrame, binnings: dict) -> pd.DataFrame:
    return pd.DataFrame({c: b.transform(X[c]) for c, b in binnings.items()}, index=X.index)
