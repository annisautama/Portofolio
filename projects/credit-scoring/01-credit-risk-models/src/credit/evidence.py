"""The scorecard read as a sum of evidence: uncertainty in WoE and IV, naive Bayes vs logistic, boosted stumps as
points, and calibration. Every function works on the binnings of woe.py, so the numbers match the champion."""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from . import config, woe

Z95 = 1.96


def _counts(b: woe.Binning, x, y):
    bins = np.searchsorted(b.edges, np.asarray(x, float), side="left")
    k = len(b.edges) + 1
    bad = np.bincount(bins, weights=y, minlength=k).astype(float)
    good = np.bincount(bins, minlength=k) - bad
    return good, bad


def woe_table(b: woe.Binning, x, y) -> pd.DataFrame:
    """WoE is a log likelihood ratio, ln P(bin | good) / P(bin | bad), estimated from counts. Its standard error
    is sqrt(1/good + 1/bad) (delta method on two log proportions); a bin whose 95 % interval covers 0 carries no
    evidence either way."""
    good, bad = _counts(b, x, y)
    g, d = good + woe.EPS, bad + woe.EPS
    w = np.log((g / g.sum()) / (d / d.sum()))
    se = np.sqrt(1 / g + 1 / d)
    lows, highs = np.r_[-np.inf, b.edges], np.r_[b.edges, np.inf]
    return pd.DataFrame(
        {
            "from": lows,
            "to": highs,
            "good": good.astype(int),
            "bad": bad.astype(int),
            "woe": w,
            "se": se,
            "ci_low": w - Z95 * se,
            "ci_high": w + Z95 * se,
            "evidence": np.where(np.abs(w) > Z95 * se, "yes", "no"),
        }
    )


def iv(good, bad) -> float:
    g, d = good + woe.EPS, bad + woe.EPS
    pg, pd_ = g / g.sum(), d / d.sum()
    return float(((pg - pd_) * np.log(pg / pd_)).sum())


def iv_noise(b: woe.Binning, x, y, n_perm: int = 300, seed: int = config.SEED) -> dict:
    """IV is the symmetric (Jeffreys) divergence between the good and bad distributions over bins. It is never
    negative, so noise alone gives a positive IV: under no relation its expectation is about (k - 1) / n_eff, with
    n_eff = n_good * n_bad / n. The permutation test shuffles the labels to measure that floor directly."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    good, bad = _counts(b, x, y)
    observed = iv(good, bad)
    rng = np.random.default_rng(seed)
    null = np.array([iv(*_counts(b, x, rng.permutation(y))) for _ in range(n_perm)])
    k, nb = len(good), y.sum()
    n_eff = nb * (len(y) - nb) / len(y)
    return {
        "bins": int(k),
        "iv": observed,
        "iv_noise_expected": (k - 1) / n_eff,
        "iv_noise_p95": float(np.quantile(null, 0.95)),
        "p_value": float((1 + (null >= observed).sum()) / (1 + n_perm)),
    }


def naive_bayes_logit(W: pd.DataFrame, y_train) -> np.ndarray:
    """Adding WoE is naive Bayes: log-odds of bad = prior log-odds - sum of WoE, with no fitting. It is right only
    if the characteristics are independent given the outcome; correlated ones count the same evidence twice."""
    prior = np.log(np.mean(y_train) / (1 - np.mean(y_train)))
    return prior - W.sum(axis=1).to_numpy()


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error on equal-count bands: mean |predicted - observed|, weighted by accounts."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    band = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False).to_numpy()
    return float(sum(abs(p[band == b].mean() - y[band == b].mean()) * (band == b).mean() for b in range(bins)))


def scores(y, p) -> dict:
    return {
        "gini": float(2 * roc_auc_score(y, p) - 1),
        "log_loss": float(log_loss(y, p)),
        "brier": float(np.mean((np.asarray(p) - np.asarray(y)) ** 2)),
        "ece": ece(y, p),
        "mean_pd": float(np.mean(p)),
    }


def temperature(logit_train, y_train) -> LogisticRegression:
    """One slope and one intercept on the log-odds (Platt / temperature scaling): shrinks over-confident evidence
    without changing the ranking, so Gini is unchanged."""
    return LogisticRegression(C=1e6, max_iter=1000).fit(np.asarray(logit_train).reshape(-1, 1), y_train)


# ---- boosted stumps as a scorecard -------------------------------------------------------------------------------


def fit_stumps(X: pd.DataFrame, y, n: int = 300, lr: float = 0.1) -> GradientBoostingClassifier:
    """Gradient boosting with depth-1 trees. Each tree splits one characteristic once, so the model stays additive:
    log-odds = intercept + sum over characteristics of a step function, exactly the form of a points scorecard."""
    return GradientBoostingClassifier(
        max_depth=1, n_estimators=n, learning_rate=lr, subsample=0.8, random_state=config.SEED
    ).fit(X, y)


def stump_steps(model: GradientBoostingClassifier, features: list) -> dict:
    """Collapse the trees into one step function per characteristic: {feature: (cut points, log-odds per step)}."""
    parts = {f: [] for f in features}
    for est in model.estimators_[:, 0]:
        t = est.tree_
        if t.node_count < 3:
            continue
        f, thr = features[t.feature[0]], t.threshold[0]
        left, right = t.value[t.children_left[0]][0][0], t.value[t.children_right[0]][0][0]
        parts[f].append((thr, model.learning_rate * left, model.learning_rate * right))
    steps = {}
    for f, sp in parts.items():
        if not sp:
            continue
        cuts = np.unique([s[0] for s in sp])
        reps = np.r_[cuts[0] - 1, (cuts[:-1] + cuts[1:]) / 2, cuts[-1] + 1]  # one point inside each step
        vals = np.array([sum(lv if r <= thr else rv for thr, lv, rv in sp) for r in reps])
        steps[f] = (cuts, vals)
    return steps


def stump_logit(model, steps: dict, X: pd.DataFrame) -> np.ndarray:
    base = model._raw_predict_init(X.iloc[:1].to_numpy())[0, 0]
    z = np.full(len(X), base)
    for f, (cuts, vals) in steps.items():
        z += vals[np.searchsorted(cuts, X[f].to_numpy(), side="left")]
    return z


def stump_points(model, steps: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Points per step, on the same scale as the champion (600 at 50:1 odds, 20 points to double the odds)."""
    factor = config.PDO / np.log(2)
    offset = config.SCORE_BASE - factor * np.log(config.ODDS_BASE)
    base = model._raw_predict_init(X.iloc[:1].to_numpy())[0, 0]
    k = len(steps)
    rows = []
    for f, (cuts, vals) in steps.items():
        lows, highs = np.r_[-np.inf, cuts], np.r_[cuts, np.inf]
        for lo, hi, v in zip(lows, highs, vals):
            rows.append(
                {"feature": f, "from": lo, "to": hi, "log_odds": v, "points": offset / k - factor * (v + base / k)}
            )
    t = pd.DataFrame(rows)
    t["points"] = t["points"].round().astype(int)
    return t


def gini_inside_cutoff(y, p, approval_rates=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)) -> pd.DataFrame:
    """Gini measured only on the accounts a cut-off would approve. The rejected tail holds the easy-to-rank bad
    accounts, so the same model looks weaker on a booked portfolio: compare Gini across books at equal approval."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    rows = []
    for a in approval_rates:
        keep = order[: int(round(a * len(p)))]
        rows.append({"approval_rate": a, "bad_rate": y[keep].mean(), "gini": 2 * roc_auc_score(y[keep], p[keep]) - 1})
    return pd.DataFrame(rows)


def quantile_snap(X: pd.DataFrame, ref: pd.DataFrame, q: int = 10) -> pd.DataFrame:
    """Replace each characteristic by its decile on the training data, so the stumps can only cut at deciles and
    the points table stays short enough to read."""
    out = X.copy()
    for c in X.columns:
        edges = np.unique(np.quantile(ref[c], np.linspace(0, 1, q + 1)[1:-1]))
        out[c] = np.searchsorted(edges, X[c].to_numpy(), side="left")
    return out
