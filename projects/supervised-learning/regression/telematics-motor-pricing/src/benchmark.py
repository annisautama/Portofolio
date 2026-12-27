"""External benchmark: the same frequency pipeline on real claims (French motor TPL, freMTPL2freq,
678,013 policies).

The synthetic telematics portfolio cannot show how the method behaves on real claims. freMTPL2freq
has no telematics, but it is the standard public benchmark of actuarial learning, so it tests the
parts of the pipeline that do not depend on telematics: the Poisson GLM tariff, the LightGBM
challenger, the evaluation design and the validation metrics.

Usage:  python -m src.benchmark          (about 5 minutes; downloads the data on first use)
"""

from __future__ import annotations

import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold

from src import metrics as mtr
from src import settings as cfg

RATING = [
    "Area",
    "VehPower",
    "VehAge",
    "DrivAge",
    "BonusMalus",
    "VehBrand",
    "VehGas",
    "Density",
    "Region",
]
CATEGORICAL = ["Area", "VehBrand", "VehGas", "Region"]
DRIV_BINS = [17, 20, 25, 30, 40, 50, 70, 120]
DRIV_LABELS = ["18-20", "21-25", "26-30", "31-40", "41-50", "51-70", "71+"]
VEH_BINS = [-1, 0, 10, 200]
VEH_LABELS = ["0", "1-10", "11+"]
# GLM in the style of the classical benchmark GLM of Noll, Salzmann & Wüthrich (2018): banded ages
# and power, capped bonus-malus, log density, categorical brand, fuel and region.
GLM_FORMULA = (
    "C(Area) + C(veh_power) + C(veh_age_band, Treatment('1-10'))"
    " + C(driv_age_band, Treatment('41-50'))"
    " + bonus_malus + log_density + C(VehBrand) + C(VehGas) + C(Region)"
)
LGBM_PARAMS = dict(
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_estimators=4000,
    verbose=-1,
)


def download(force: bool = False) -> None:
    """Fetch freMTPL2freq from OpenML (MD5 checked by scikit-learn) and store it as parquet."""
    if cfg.BENCH_PATH.exists() and not force:
        return
    from sklearn.datasets import fetch_openml

    cfg.BENCH_DIR.mkdir(parents=True, exist_ok=True)
    df = fetch_openml(
        data_id=cfg.BENCH_OPENML_ID,
        as_frame=True,
        data_home=cfg.BENCH_DIR / "cache",
        parser="pandas",
    ).frame
    df.to_parquet(cfg.BENCH_PATH, index=False)


def load() -> pd.DataFrame:
    """Load and apply the usual data corrections: at most 4 claims and at most one year of exposure
    per policy."""
    df = pd.read_parquet(cfg.BENCH_PATH)
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).str.strip("'")
    df["ClaimNb"] = df["ClaimNb"].astype(float).clip(upper=4)
    df["Exposure"] = df["Exposure"].astype(float).clip(upper=1)
    return df.reset_index(drop=True)


def duplicate_groups(df: pd.DataFrame) -> np.ndarray:
    """Policies with identical rating variables share a group id. In freMTPL2 such rows often look
    like the same
    risk split into several records; keeping them in one fold is the analogue of the SMOTE
    clusters."""
    key = pd.util.hash_pandas_object(df[RATING].astype(str), index=False)
    return pd.factorize(key)[0]


def add_glm_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["veh_power"] = out["VehPower"].clip(upper=9).astype(int).astype(str)
    out["veh_age_band"] = pd.cut(out["VehAge"], VEH_BINS, labels=VEH_LABELS).astype(str)
    out["driv_age_band"] = pd.cut(out["DrivAge"], DRIV_BINS, labels=DRIV_LABELS).astype(str)
    out["bonus_malus"] = out["BonusMalus"].clip(upper=150)
    out["log_density"] = np.log(out["Density"])
    out["log_exposure"] = np.log(out["Exposure"])
    return out


def fit_glm(train: pd.DataFrame):
    data = add_glm_columns(train)
    return smf.glm(
        f"ClaimNb ~ {GLM_FORMULA}", data, family=sm.families.Poisson(), offset=data["log_exposure"]
    ).fit()


def glm_rate(res, df: pd.DataFrame) -> np.ndarray:
    data = add_glm_columns(df)
    return np.asarray(res.predict(data, offset=np.zeros(len(data))))


def fit_lgbm(train: pd.DataFrame, groups) -> tuple:
    """LightGBM Poisson with log(exposure) offset, early stopping on held-out groups, balance
    factor."""
    tr, va = next(
        GroupShuffleSplit(1, test_size=0.2, random_state=cfg.RANDOM_STATE).split(
            train, groups=groups
        )
    )
    a, b = train.iloc[tr], train.iloc[va]
    cats = {c: sorted(train[c].unique()) for c in CATEGORICAL}

    def design(d):
        x = d[RATING].copy()
        for c in CATEGORICAL:
            x[c] = pd.Categorical(x[c], categories=cats[c])
        x["Density"] = np.log(x["Density"])
        return x

    base = np.log(a.ClaimNb.sum() / a.Exposure.sum())
    model = lgb.LGBMRegressor(objective="poisson", random_state=cfg.RANDOM_STATE, **LGBM_PARAMS)
    model.fit(
        design(a),
        a.ClaimNb,
        init_score=np.log(a.Exposure) + base,
        eval_set=[(design(b), b.ClaimNb)],
        eval_init_score=[np.log(b.Exposure) + base],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )

    def raw(d):
        return model.predict(design(d), raw_score=True, num_iteration=model.best_iteration_) + base

    balance = b.ClaimNb.sum() / np.sum(np.exp(raw(b)) * b.Exposure)
    return (lambda d: np.exp(raw(d)) * balance), model.best_iteration_


def oof_predictions(df: pd.DataFrame, groups, grouped: bool = True) -> pd.DataFrame:
    """Out-of-fold claim frequency of the homogeneous model, the GLM and LightGBM."""
    folds = (
        GroupKFold(cfg.N_FOLDS).split(df, groups=groups)
        if grouped
        else KFold(cfg.N_FOLDS, shuffle=True, random_state=cfg.RANDOM_STATE).split(df)
    )
    out = pd.DataFrame(index=df.index, columns=["homogeneous", "glm", "gbm", "fold"], dtype=float)
    for k, (tr, te) in enumerate(folds):
        train, test = df.iloc[tr], df.iloc[te]
        out.loc[test.index, "homogeneous"] = train.ClaimNb.sum() / train.Exposure.sum()
        out.loc[test.index, "glm"] = glm_rate(fit_glm(train), test)
        gbm, _ = fit_lgbm(train, groups[tr])
        out.loc[test.index, "gbm"] = gbm(test)
        out.loc[test.index, "fold"] = k
        print(f"fold {k + 1}/{cfg.N_FOLDS} done", flush=True)
    return out


def summarise(df: pd.DataFrame, oof: pd.DataFrame) -> dict:
    y, e = df.ClaimNb.to_numpy(), df.Exposure.to_numpy()
    return {
        m: {
            "poisson_deviance": mtr.poisson_deviance(y, e, oof[m]),
            "deviance_explained": 1
            - mtr.poisson_deviance(y, e, oof[m]) / mtr.poisson_deviance(y, e, oof["homogeneous"]),
            "gini": mtr.gini(y, e, oof[m]) if m != "homogeneous" else 0.0,
        }
        for m in ("homogeneous", "glm", "gbm")
    }


def run() -> dict:
    download()
    df = load()
    groups = duplicate_groups(df)
    sizes = pd.Series(groups).map(pd.Series(groups).value_counts())
    res = {
        "data": {
            "policies": int(len(df)),
            "policy_years": float(df.Exposure.sum()),
            "claims": float(df.ClaimNb.sum()),
            "frequency": float(df.ClaimNb.sum() / df.Exposure.sum()),
            "groups": int(groups.max() + 1),
            "share_policies_in_duplicate_groups": float((sizes > 1).mean()),
            "largest_group": int(sizes.max()),
            "sha256_parquet": hashlib.sha256(cfg.BENCH_PATH.read_bytes()).hexdigest(),
        }
    }
    oof = oof_predictions(df, groups, grouped=True)
    res["grouped_cv"] = summarise(df, oof)
    y, e = df.ClaimNb.to_numpy(), df.Exposure.to_numpy()
    res["bootstrap_gbm_minus_glm"] = mtr.bootstrap_gini_diff(
        y, e, oof["glm"], oof["gbm"], groups, n=200
    )
    dec = mtr.decile_table(y, e, oof["glm"])
    res["glm_calibration"] = {
        "obs_over_exp_min": float(dec.obs_over_exp.min()),
        "obs_over_exp_max": float(dec.obs_over_exp.max()),
        "top_over_bottom_decile": float(dec.observed_freq.iloc[-1] / dec.observed_freq.iloc[0]),
        "deciles": dec.reset_index().to_dict(orient="list"),
    }
    res["double_lift_gbm_vs_glm"] = (
        mtr.double_lift(y, e, oof["glm"], oof["gbm"]).reset_index().to_dict(orient="list")
    )
    oof_random = oof_predictions(df, groups, grouped=False)
    res["random_cv"] = summarise(df, oof_random)
    full = fit_glm(df)
    res["glm_bonus_malus_per_10_points"] = float(np.exp(10 * full.params["bonus_malus"]))
    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    oof.assign(
        group=groups, ClaimNb=y, Exposure=e, glm_random=oof_random.glm, gbm_random=oof_random.gbm
    ).to_parquet(cfg.BENCH_OOF_PATH)
    cfg.BENCH_METRICS_PATH.write_text(json.dumps(res, indent=1, default=float))
    print(
        json.dumps(
            {k: res[k] for k in ("data", "grouped_cv", "random_cv", "bootstrap_gbm_minus_glm")},
            indent=1,
            default=float,
        )
    )
    return res


if __name__ == "__main__":
    run()
