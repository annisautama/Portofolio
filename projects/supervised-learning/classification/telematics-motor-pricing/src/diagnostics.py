"""Two methods from the actuarial literature, applied to the champion tariff.

1. Score decomposition (Fissler, Lorentzen & Mayer, 2023): the Poisson deviance of a model splits
   into miscalibration (MCB), discrimination (DSC) and uncertainty (UNC): score = MCB - DSC + UNC.
   The recalibrated predictions come from an exposure-weighted isotonic regression of observed
   frequency on the prediction.
2. Discrimination-free pricing (Lindholm, Richman, Tsanakas & Wüthrich, 2022): fit the
   best-estimate model with the protected attribute D, then average it over the portfolio
   distribution of D: h*(x) = sum_d mu(x, d) P(D = d). Dropping D from the model ("unawareness") is
   not enough in general, because other factors can proxy for D.

Usage:  python -m src.diagnostics      (after `python -m src.train` and `python -m src.benchmark`)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src import metrics as mtr
from src import models as mdl
from src import settings as cfg


def score_decomposition(counts, exposure, rate) -> dict:
    """Murphy decomposition of the exposure-weighted Poisson deviance: score = MCB - DSC + UNC."""
    y, e, r = (np.asarray(a, float) for a in (counts, exposure, rate))
    recalibrated = (
        IsotonicRegression(out_of_bounds="clip", y_min=1e-9)
        .fit(r, y / e, sample_weight=e)
        .predict(r)
    )
    score = mtr.poisson_deviance(y, e, r)
    score_rc = mtr.poisson_deviance(y, e, recalibrated)
    unc = mtr.poisson_deviance(y, e, np.full_like(r, y.sum() / e.sum()))
    return {"score": score, "MCB": score - score_rc, "DSC": unc - score_rc, "UNC": unc}


def discrimination_free_rate(
    res, df: pd.DataFrame, attribute: str, weights: pd.Series
) -> np.ndarray:
    """h*(x) = sum_d mu(x, d) P(D = d) for a GLM `res` fitted with the attribute."""
    return sum(
        w * mdl.glm_rate(res, df.assign(**{attribute: level})) for level, w in weights.items()
    )


def fairness_comparison(df: pd.DataFrame, attribute: str = "insured_sex") -> dict:
    """Best estimate (with D), unawareness (champion, without D) and discrimination-free price, all
    balanced."""
    with_d = mdl.fit_poisson_glm(df, cfg.GLM_TARIFF + f" + C({attribute})")
    without_d = mdl.fit_poisson_glm(df, cfg.GLM_TARIFF)
    weights = df[attribute].value_counts(normalize=True)
    e = df["exposure"].to_numpy()
    best = mdl.glm_rate(with_d, df)
    unaware = mdl.glm_rate(without_d, df)
    dfp = discrimination_free_rate(with_d, df, attribute, weights)
    dfp *= np.sum(best * e) / np.sum(dfp * e)  # restore the balance property
    gap = np.abs(unaware / dfp - 1)
    by_group = (
        pd.DataFrame(
            {
                "group": df[attribute],
                "e": e,
                "observed": df["nb_claim"],
                "best_estimate": best * e,
                "unawareness": unaware * e,
                "discrimination_free": dfp * e,
            }
        )
        .groupby("group")
        .sum()
    )
    by_group = by_group[["observed", "best_estimate", "unawareness", "discrimination_free"]].div(
        by_group["e"], axis=0
    )
    term = [t for t in with_d.params.index if attribute in t][0]
    return {
        "attribute": attribute,
        "weights": weights.to_dict(),
        "coef": float(with_d.params[term]),
        "p_value": float(with_d.pvalues[term]),
        "max_abs_gap": float(gap.max()),
        "p95_abs_gap": float(np.quantile(gap, 0.95)),
        "mean_abs_gap": float(gap.mean()),
        "frequency_by_group": by_group.to_dict(orient="index"),
        "gap_quantiles": {
            str(q): float(np.quantile(unaware / dfp - 1, q)) for q in (0.01, 0.05, 0.5, 0.95, 0.99)
        },
    }


def run() -> dict:
    from src import data as dat

    oof = pd.read_parquet(cfg.OOF_PATH)
    y, e = oof["nb_claim"].to_numpy(), oof["exposure"].to_numpy()
    out = {
        "decomposition_telematics": {
            m: score_decomposition(y, e, oof[m])
            for m in ("glm traditional", "glm tariff (champion)", "gbm challenger")
        }
    }
    if cfg.BENCH_OOF_PATH.exists():
        b = pd.read_parquet(cfg.BENCH_OOF_PATH)
        out["decomposition_fremtpl2"] = {
            m: score_decomposition(b.ClaimNb, b.Exposure, b[m]) for m in ("glm", "gbm")
        }
    out["discrimination_free"] = fairness_comparison(dat.load_policies())
    cfg.LITERATURE_METRICS_PATH.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:2000])
    return out


if __name__ == "__main__":
    run()
