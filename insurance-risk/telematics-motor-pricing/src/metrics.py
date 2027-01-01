"""Actuarial evaluation: Poisson / gamma deviance, Lorenz curve and Gini, calibration by decile,
double lift."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_gamma_deviance, mean_poisson_deviance


def poisson_deviance(counts, exposure, rate) -> float:
    """Exposure-weighted mean Poisson deviance of claim frequency (claims per year). Lower is
    better."""
    counts, exposure, rate = map(np.asarray, (counts, exposure, rate))
    return float(
        mean_poisson_deviance(
            counts / exposure, np.clip(rate, 1e-12, None), sample_weight=exposure
        )
    )


def gamma_deviance(severity, n_claims, pred) -> float:
    return float(
        mean_gamma_deviance(
            np.asarray(severity), np.asarray(pred), sample_weight=np.asarray(n_claims)
        )
    )


def lorenz(y, exposure, score):
    """Cumulative share of exposure vs cumulative share of claims, policies sorted from safest to
    riskiest."""
    order = np.argsort(np.asarray(score), kind="mergesort")
    y, e = np.asarray(y, float)[order], np.asarray(exposure, float)[order]
    x = np.concatenate([[0], np.cumsum(e) / e.sum()])
    c = np.concatenate([[0], np.cumsum(y) / y.sum()])
    return x, c


def gini(y, exposure, score, normalise: bool = True) -> float:
    """Gini of the ordered Lorenz curve (2 x area between diagonal and curve). Normalised by the
    oracle Gini."""
    x, c = lorenz(y, exposure, score)
    g = 1 - 2 * np.trapezoid(c, x)
    if not normalise:
        return float(g)
    xo, co = lorenz(y, exposure, np.asarray(y, float) / np.asarray(exposure, float))
    return float(g / (1 - 2 * np.trapezoid(co, xo)))


def bootstrap_gini_diff(
    y, exposure, score_a, score_b, groups=None, n: int = 300, seed: int = 0
) -> dict:
    """Paired bootstrap of Gini(b) - Gini(a) on the same policies; resamples whole clusters when
    `groups` is given."""
    rng = np.random.default_rng(seed)
    y, e, a, b = map(np.asarray, (y, exposure, score_a, score_b))
    if groups is not None:
        groups = np.asarray(groups)
        members = pd.Series(np.arange(len(y))).groupby(groups).apply(np.array).to_list()
    diffs = []
    for _ in range(n):
        if groups is None:
            i = rng.integers(0, len(y), len(y))
        else:
            i = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
        diffs.append(gini(y[i], e[i], b[i]) - gini(y[i], e[i], a[i]))
    diffs = np.array(diffs)
    return {
        "diff": float(gini(y, e, b) - gini(y, e, a)),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
        "share_positive": float((diffs > 0).mean()),
    }


def decile_table(counts, exposure, rate, q: int = 10) -> pd.DataFrame:
    """Observed vs expected claims by decile of predicted frequency."""
    df = pd.DataFrame(
        {"obs": counts, "exposure": exposure, "exp": np.asarray(rate) * np.asarray(exposure)}
    )
    df["decile"] = pd.qcut(pd.Series(rate).rank(method="first"), q, labels=range(1, q + 1))
    t = df.groupby("decile", observed=True).agg(
        policies=("obs", "size"),
        exposure=("exposure", "sum"),
        observed=("obs", "sum"),
        expected=("exp", "sum"),
    )
    t["observed_freq"] = t["observed"] / t["exposure"]
    t["expected_freq"] = t["expected"] / t["exposure"]
    t["obs_over_exp"] = t["observed"] / t["expected"]
    return t


def double_lift(counts, exposure, rate_old, rate_new, q: int = 10) -> pd.DataFrame:
    """Sort by new/old ratio; in each bucket compare observed frequency with each model's
    prediction."""
    ratio = np.asarray(rate_new) / np.asarray(rate_old)
    df = pd.DataFrame(
        {
            "obs": counts,
            "e": exposure,
            "old": np.asarray(rate_old) * exposure,
            "new": np.asarray(rate_new) * exposure,
        }
    )
    df["bucket"] = pd.qcut(pd.Series(ratio).rank(method="first"), q, labels=range(1, q + 1))
    t = df.groupby("bucket", observed=True)[["obs", "old", "new", "e"]].sum()
    base = t["obs"].sum() / t["e"].sum()
    return pd.DataFrame(
        {
            "observed": t["obs"] / t["e"] / base,
            "old_model": t["old"] / t["e"] / base,
            "new_model": t["new"] / t["e"] / base,
        }
    )


def frequency_report(counts, exposure, rate) -> dict:
    return {
        "poisson_deviance": poisson_deviance(counts, exposure, rate),
        "gini": gini(counts, exposure, rate),
        "predicted_over_observed": float(np.sum(np.asarray(rate) * exposure) / np.sum(counts)),
    }


def knn_leakage_auc(train_x, train_claim, test_x, test_claim, k: int = 5) -> float:
    """How well do a test policy's nearest training neighbours predict whether it claims?

    On real portfolios this is a weak signal. On a SMOTE-generated portfolio a random split makes
    it strong, because synthetic claimants are interpolated between real claimants and land next to
    each other.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.neighbors import NearestNeighbors

    idx = NearestNeighbors(n_neighbors=k).fit(train_x).kneighbors(test_x, return_distance=False)
    return float(roc_auc_score(np.asarray(test_claim), np.asarray(train_claim)[idx].mean(1)))
