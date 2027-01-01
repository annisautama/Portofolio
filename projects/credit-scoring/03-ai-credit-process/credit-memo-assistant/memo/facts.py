"""Facts about each account, computed by the systems of part 01 (scorecard, CCF), never by a language model."""

import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

sys.path.insert(0, str(config.PART1))
from src.credit import config as c1  # noqa: E402
from src.credit import exposure, features, scorecard  # noqa: E402


def band(pd_: float) -> str:
    return "low" if pd_ < config.LOW_PD else "high" if pd_ > config.HIGH_PD else "medium"


def build(n: int | None = None) -> pd.DataFrame:
    """Scorecard trained on part 01's training accounts; facts for its untouched test accounts."""
    raw = features.load()
    A = features.build(raw)
    y = A[c1.TARGET].to_numpy()
    tr, te = train_test_split(A.index, test_size=c1.TEST_SIZE, stratify=y, random_state=c1.SEED)
    sc = scorecard.fit_scorecard(A.loc[tr, features.FEATURES], y[A.index.get_indexer(tr)])
    d = A.loc[tr]
    ccf = exposure.fit_ccf(
        d[d[c1.TARGET] == 1].utilisation_apr,
        exposure.realised_ccf(
            d[d[c1.TARGET] == 1].limit, d[d[c1.TARGET] == 1].balance_apr, d[d[c1.TARGET] == 1].balance
        ),
    )
    t = A.loc[te]
    r = raw.loc[te]
    f = pd.DataFrame(
        {
            "account": r.ID.astype(int).to_numpy(),
            "limit": t.limit.to_numpy(),
            "balance": np.clip(t.balance.to_numpy(), 0, None),
            "utilisation": np.clip(t.utilisation.to_numpy(), 0, None),
            "worst_months_late_6m": t.max_delinquency.to_numpy().astype(int),
            "months_late_now": t.current_delinquency.to_numpy().astype(int),
            "statements_late_6m": t.months_delinquent.to_numpy().astype(int),
            "high_use_3m": (
                (
                    r[["BILL_AMT1", "BILL_AMT2", "BILL_AMT3"]].to_numpy()
                    > config.HIGH_UTILISATION * t[["limit"]].to_numpy()
                ).all(axis=1)
            ),
            "score": sc.score(t).round().astype(int),
            "pd": sc.predict_pd(t),
            "defaulted_next_month": t[c1.TARGET].to_numpy(),
        },
        index=te,
    )
    for col in config.PROTECTED:  # kept only so that governance can test fairness; never sent to a drafter
        f[col] = r[col].to_numpy()
    f["band"] = f.pd.map(band)
    f["requested_limit"] = (f.limit * (1 + config.REQUESTED_INCREASE)).round(-3)
    f["ead_requested"] = exposure.ead(ccf, f.requested_limit, f.balance)
    f["el_requested"] = f.pd * f.ead_requested * config.LGD
    f["el_share_requested"] = f.el_requested / f.requested_limit
    f = f.reset_index(drop=True)
    return f if n is None else f.sample(n, random_state=config.SEED).reset_index(drop=True)
