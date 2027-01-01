"""Roll rates between delinquency buckets, from six monthly statements of credit card accounts (April-September)."""

import numpy as np
import pandas as pd

from . import config

# Repayment status codes: -2 no balance, -1 paid in full, 0 minimum paid, k = payment k months late.
PAY_MONTHS = ["PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0"]  # April ... September
BILL_MONTHS = ["BILL_AMT6", "BILL_AMT5", "BILL_AMT4", "BILL_AMT3", "BILL_AMT2", "BILL_AMT1"]
BUCKETS = ["Current", "1-2 months late", "3-5 months late", "6+ months late"]


def bucket(status) -> np.ndarray:
    s = np.asarray(status)
    return np.select([s <= 0, s <= 2, s <= 5], [0, 1, 2], 3)


def load(path=config.CARDS) -> pd.DataFrame:
    return pd.read_csv(path)


def matrix(cards: pd.DataFrame, weight: str = "count") -> pd.DataFrame:
    """Share of accounts (or of balance) in each bucket one month later, pooled over the five monthly steps."""
    m = np.zeros((4, 4))
    for (p0, p1), b0 in zip(zip(PAY_MONTHS[:-1], PAY_MONTHS[1:]), BILL_MONTHS[:-1]):
        a, b = bucket(cards[p0]), bucket(cards[p1])
        w = np.ones(len(cards)) if weight == "count" else np.clip(cards[b0].to_numpy(float), 0, None)
        np.add.at(m, (a, b), w)
    t = pd.DataFrame(m, index=BUCKETS, columns=BUCKETS)
    return t.div(t.sum(axis=1), axis=0)


def flow_rates(t: pd.DataFrame) -> pd.Series:
    """Share of each bucket that rolls one bucket worse a month later (the classic collections flow rate)."""
    return pd.Series({f"{BUCKETS[i]} -> {BUCKETS[i + 1]}": t.iloc[i, i + 1] for i in range(3)})


def write_off_probability(t: pd.DataFrame, months: int = 12) -> pd.Series:
    """Probability of reaching 6+ months late within `months`, starting from each bucket.

    6+ months late is treated as charged off (absorbing), as a lender writes a card off at 180 days past due.
    """
    p = t.to_numpy().copy()
    p[3] = [0, 0, 0, 1]
    pm = np.linalg.matrix_power(p, months)
    return pd.Series(pm[:, 3], index=BUCKETS)
