"""Load the UCI credit card data and derive behavioural features from the six-month history.

Column months: PAY_0 and BILL_AMT1 are September 2005 (the latest), PAY_6 and BILL_AMT6 are April 2005. The target
is default on the October payment.
"""

import numpy as np
import pandas as pd

from . import config

PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAID = [f"PAY_AMT{i}" for i in range(1, 7)]

FEATURES = [
    "limit",
    "months_delinquent",
    "max_delinquency",
    "current_delinquency",
    "utilisation",
    "utilisation_change",
    "payment_ratio",
    "avg_payment_ratio",
    "months_full_payer",
]


def load(path=config.RAW) -> pd.DataFrame:
    d = pd.read_csv(path).rename(columns={"default payment next month": config.TARGET, "LIMIT_BAL": "limit"})
    return d


def _ratio(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    return np.where(den > 0, num / np.where(den > 0, den, 1), 1.0)


def build(d: pd.DataFrame) -> pd.DataFrame:
    """Behavioural features as of the September statement; none uses information after it."""
    out = pd.DataFrame(index=d.index)
    status = d[PAY].clip(lower=0)  # -2, -1, 0 = no delinquency; k = k months late
    out["limit"] = d["limit"].astype(float)
    out["months_delinquent"] = (status > 0).sum(axis=1)
    out["max_delinquency"] = status.max(axis=1)
    out["current_delinquency"] = status["PAY_0"]
    bal = d[BILL].clip(lower=0).to_numpy(float)
    lim = d["limit"].to_numpy(float)[:, None]
    util = np.clip(bal / lim, 0, 1.5)
    out["utilisation"] = util[:, 0]
    out["utilisation_change"] = util[:, 0] - util[:, 5]
    # payment made in month t against the statement of month t+1 (the bill it settles)
    prev_bill = bal[:, 1:]
    paid = d[PAID[:5]].to_numpy(float)
    ratios = np.clip(_ratio(paid, prev_bill), 0, 1)
    out["payment_ratio"] = ratios[:, 0]
    out["avg_payment_ratio"] = ratios.mean(axis=1)
    out["months_full_payer"] = (ratios >= 0.99).sum(axis=1)
    # balances used by the exposure and economics models
    out["balance"] = bal[:, 0]
    out["balance_apr"] = bal[:, 5]
    out["utilisation_apr"] = np.clip(bal[:, 5] / lim[:, 0], 0, 1.5)
    out["revolving"] = np.clip(bal[:, 1] - paid[:, 0], 0, None)  # August balance not repaid in September
    out[config.TARGET] = d[config.TARGET].to_numpy()
    return out
