"""PD models: a weight-of-evidence logistic scorecard (champion) and gradient boosting (challenger)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import config, woe


@dataclass
class Scorecard:
    binnings: dict
    model: LogisticRegression
    features: list

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(woe.transform_all(X[self.features], self.binnings))[:, 1]

    def points_table(self) -> pd.DataFrame:
        """Points per bin. Summing a customer's points gives the score; higher means safer."""
        factor = config.PDO / np.log(2)
        offset = config.SCORE_BASE - factor * np.log(config.ODDS_BASE)
        k = len(self.features)
        rows = []
        for coef, f in zip(self.model.coef_[0], self.features):
            b = self.binnings[f]
            lows = np.r_[-np.inf, b.edges]
            highs = np.r_[b.edges, np.inf]
            for lo, hi, w, br, n in zip(lows, highs, b.woe, b.bad_rate, b.count):
                # log-odds of bad = intercept + sum(coef * woe); the intercept is spread evenly over features
                pts = offset / k - factor * (coef * w + self.model.intercept_[0] / k)
                rows.append(
                    {"feature": f, "from": lo, "to": hi, "woe": w, "bad_rate": br, "accounts": int(n), "points": pts}
                )
        t = pd.DataFrame(rows)
        t["points"] = t["points"].round().astype(int)
        return t

    def score(self, X: pd.DataFrame) -> np.ndarray:
        p = self.predict_pd(X)
        factor = config.PDO / np.log(2)
        offset = config.SCORE_BASE - factor * np.log(config.ODDS_BASE)
        return offset + factor * np.log((1 - p) / p)


def fit_scorecard(X: pd.DataFrame, y, features=None, min_iv: float = 0.02) -> Scorecard:
    features = list(features or X.columns)
    binnings = woe.fit_all(X[features], y)
    keep = [f for f in features if binnings[f].iv >= min_iv]
    W = woe.transform_all(X[keep], {f: binnings[f] for f in keep})
    model = LogisticRegression(C=1.0, max_iter=1000).fit(W, y)
    # a WoE scorecard should have all-negative coefficients (higher WoE = safer = lower PD); drop any that flip
    while (model.coef_[0] > 0).any():
        keep = [f for f, c in zip(keep, model.coef_[0]) if c <= 0]
        W = W[keep]
        model = LogisticRegression(C=1.0, max_iter=1000).fit(W, y)
    return Scorecard({f: binnings[f] for f in keep}, model, keep)


def fit_challenger(X: pd.DataFrame, y) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        l2_regularization=1.0,
        random_state=config.SEED,
    ).fit(X, y)


def gini(y, p) -> float:
    return 2 * roc_auc_score(y, p) - 1


def ks(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    cb = np.cumsum(y[order]) / y.sum()
    cg = np.cumsum(1 - y[order]) / (1 - y).sum()
    return float(np.max(np.abs(cb - cg)))


def calibration_table(y, p, bands: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["band"] = pd.qcut(d.p.rank(method="first"), bands, labels=False) + 1
    return d.groupby("band").agg(accounts=("y", "size"), predicted_pd=("p", "mean"), observed_rate=("y", "mean"))
