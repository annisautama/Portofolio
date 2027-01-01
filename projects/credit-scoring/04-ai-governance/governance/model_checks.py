"""Validation of the credit scorecard: fairness, explainability and drift."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

GROUPS = {
    "SEX": {1: "male", 2: "female"},
    "MARRIAGE": {1: "married", 2: "single", 3: "other"},
    "EDUCATION": {
        1: "graduate school",
        2: "university",
        3: "high school",
        4: "other",
        5: "other",
        6: "other",
        0: "other",
    },
}


def age_band(age) -> pd.Series:
    return pd.cut(age, [0, 29, 39, 49, 200], labels=["under 30", "30-39", "40-49", "50 and over"]).astype(str)


def group_table(f: pd.DataFrame, approve_below: float, min_share: float = 0.05) -> pd.DataFrame:
    """Approval, outcome and accuracy by protected group. The model never saw these columns.

    Groups with fewer than `min_share` of the accounts are reported but not judged (`judged` is False): their
    rates are too noisy, and here they are unknown codes in the data.
    """
    approved = f.pd < approve_below
    rows = []
    cols = {**{k: f[k].map(v).fillna("other") for k, v in GROUPS.items()}, "AGE": age_band(f.AGE)}
    for attr, g in cols.items():
        share = g.value_counts(normalize=True)
        rates = approved.groupby(g).mean()[share >= min_share]
        for name, idx in g.groupby(g).groups.items():
            s = f.loc[idx]
            a = approved.loc[idx]
            rows.append(
                {
                    "characteristic": attr,
                    "group": name,
                    "accounts": len(s),
                    "judged": bool(share[name] >= min_share),
                    "approval_rate": float(a.mean()),
                    "adverse_impact_ratio": float(a.mean() / rates.max()),
                    "default_rate_if_approved": float(s.defaulted_next_month[a].mean()) if a.any() else np.nan,
                    "gini": float(2 * roc_auc_score(s.defaulted_next_month, s.pd) - 1)
                    if s.defaulted_next_month.nunique() == 2
                    else np.nan,
                    "predicted_pd": float(s.pd.mean()),
                    "observed_default_rate": float(s.defaulted_next_month.mean()),
                }
            )
    t = pd.DataFrame(rows)
    t["calibration_gap"] = t.predicted_pd - t.observed_default_rate
    return t


def psi(expected, actual, bins=10) -> float:
    """Population stability index of `actual` against `expected`, on the deciles of `expected`."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())


def psi_categorical(expected: pd.Series, actual: pd.Series) -> float:
    cats = sorted(set(expected) | set(actual))
    e = expected.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=1e-4)
    a = actual.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=1e-4)
    return float(((a - e) * np.log(a / e)).sum())


def reason_codes(points: pd.DataFrame, X: pd.DataFrame, k: int = 2) -> pd.DataFrame:
    """Adverse action reasons: the characteristics where the account lost most points against the best bin."""
    lost = {}
    for feat, t in points.groupby("feature"):
        t = t.sort_values("to")
        idx = np.searchsorted(t["to"].to_numpy(), X[feat].to_numpy(), side="left")
        idx = np.clip(idx, 0, len(t) - 1)
        lost[feat] = t.points.max() - t.points.to_numpy()[idx]
    lost = pd.DataFrame(lost, index=X.index)
    order = np.argsort(-lost.to_numpy(), axis=1)[:, :k]
    names = np.array(lost.columns)[order]
    return pd.DataFrame({f"reason_{i + 1}": names[:, i] for i in range(k)}, index=X.index).assign(
        points_lost=np.take_along_axis(lost.to_numpy(), order[:, :1], axis=1).ravel()
    )
