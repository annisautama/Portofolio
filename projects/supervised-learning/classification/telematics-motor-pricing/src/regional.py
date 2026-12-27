"""Regional benchmarks on real claims closer to Indonesia: motorcycles (Sweden) and Southeast Asia
(Singapore).

No Indonesian policy-level claims data is public: the Indonesian studies on motor claims use
confidential company data. These two public portfolios test the parts of the tariff that matter
most in Indonesia and that the telematics portfolio cannot show: motorcycles, theft cover,
location, and a No Claims Discount system.

Usage:  python -m src.regional      (downloads about 0.3 MB on first use; under a minute)
"""

from __future__ import annotations

import hashlib
import json
import urllib.request

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.model_selection import KFold

from src import metrics as mtr
from src import settings as cfg

FULL_CREDIBILITY_CLAIMS = 1082

# -------------------------------------------------------------------------------------------- data


def download(force: bool = False) -> None:
    cfg.REGIONAL_DIR.mkdir(parents=True, exist_ok=True)
    for name, sha in cfg.REGIONAL_SHA256.items():
        path = cfg.REGIONAL_DIR / f"{name}.rda"
        if path.exists() and not force:
            continue
        with urllib.request.urlopen(
            cfg.CAS_URL.format(commit=cfg.CAS_COMMIT, name=name), timeout=120
        ) as r:
            blob = r.read()
        if hashlib.sha256(blob).hexdigest() != sha:
            raise ValueError(f"checksum mismatch for {name}")
        path.write_bytes(blob)


def _read(name: str) -> pd.DataFrame:
    import pyreadr

    return list(pyreadr.read_r(str(cfg.REGIONAL_DIR / f"{name}.rda")).values())[0]


AREA = {
    "Central parts of Sweden's three largest cities": "1 big-city centre",
    "Suburbs; middle-sized cities": "2 suburbs, middle-sized cities",
    "Lesser towns except Gotland; Northern towns": "3 lesser towns",
    "Small towns; countryside except Gotland; Northern countryside": "4 small towns, countryside",
    "Northern countryside": "5 north and Gotland",
    "Northern towns": "5 north and Gotland",
    "Gotland (Sweden's largest island)": "5 north and Gotland",
}
EV = {
    "EV ratio <5": "1 <5",
    "EV ratio 6-8": "2 6-8",
    "EV ratio 9-12": "3 9-12",
    "EV ratio 13-15": "4 13-15",
    "EV ratio 16-19": "5 16-19",
    "EV ratio 20-24": "6 20+",
    "EV ratio >25": "6 20+",
}
OWNER_BINS, OWNER_LABELS = (
    [15, 25, 30, 40, 50, 60, 120],
    ["16-25", "26-30", "31-40", "41-50", "51-60", "61+"],
)
VEH_BINS, VEH_LABELS = (
    [-1, 1, 3, 5, 10, 15, 20, 120],
    ["0-1", "2-3", "4-5", "6-10", "11-15", "16-20", "21+"],
)


def load_motorcycle() -> tuple[pd.DataFrame, dict]:
    """Swedish motorcycles: drop records without exposure and the one owner aged 0; band ages;
    group sparse levels."""
    raw = _read("swmotorcycle")
    keep = (raw["Exposure"] > 0) & (raw["OwnerAge"] >= 16)
    dropped = {
        "no_exposure": int((raw["Exposure"] <= 0).sum()),
        "claims_on_dropped_rows": int(raw.loc[~keep, "ClaimNb"].sum()),
        "owner_age_below_16": int((raw["OwnerAge"] < 16).sum()),
    }
    df = raw[keep].reset_index(drop=True)
    first_word = df["Area"].str.split(";").str[0].str.strip()
    df["area"] = (
        df["Area"].map(AREA).fillna(first_word.map({k.split(";")[0]: v for k, v in AREA.items()}))
    )
    df["ev_class"] = df["RiskClass"].map(EV)
    df["owner_age"] = pd.cut(df["OwnerAge"], OWNER_BINS, labels=OWNER_LABELS).astype(str)
    df["vehicle_age"] = pd.cut(df["VehAge"], VEH_BINS, labels=VEH_LABELS).astype(str)
    df["bonus"] = df["BonusClass"].astype(str)
    df["gender"] = df["Gender"].astype(str)
    df = df.rename(columns={"ClaimNb": "claims", "Exposure": "exposure", "ClaimAmount": "amount"})
    if df["area"].isna().any() or df["ev_class"].isna().any():
        raise ValueError("unmapped area or EV class")
    return df, dropped


def load_singapore() -> pd.DataFrame:
    """Singapore 1993: NCD, driver age (not recorded for commercial vehicles), vehicle age and
    type."""
    raw = _read("sgautonb")
    df = pd.DataFrame(
        {
            "claims": raw["Clm_Count"].astype(float),
            "exposure": raw["Exp_weights"].astype(float),
            "ncd": raw["NCD"].astype(int).astype(str),
        }
    )
    age = raw["AgeCat"].astype(int)
    df["driver_age"] = np.select(
        [raw["PC"] == 0, age <= 3, age == 4], ["n/a (commercial)", "up to 35", "36-45"], "46+"
    )
    vage = raw["VAgeCat"].astype(int)
    df["vehicle_age"] = np.select([vage == 0, vage <= 2, vage <= 4], ["0", "1-2", "3-10"], "11+")
    vt = raw["VehicleType"].astype(str)
    df["vehicle_type"] = np.where(
        vt == "A", "private car", np.where(vt == "G", "goods vehicle", "other")
    )
    return df


# ------------------------------------------------------------------------------------------ models

MC_TERMS = {
    "owner_age": "41-50",
    "vehicle_age": "6-10",
    "area": "4 small towns, countryside",
    "ev_class": "3 9-12",
    "bonus": "BM7",
    "gender": "Male",
}
# vehicle type is left out: "n/a (commercial)" driver age already marks every non-private vehicle
# (collinear).
SG_TERMS = {"ncd": "0", "driver_age": "up to 35", "vehicle_age": "0"}


def formula(terms: dict) -> str:
    return " + ".join(f"C({t}, Treatment('{base}'))" for t, base in terms.items())


def fit_glm(df: pd.DataFrame, terms: dict):
    return smf.glm(
        f"claims ~ {formula(terms)}",
        df,
        family=sm.families.Poisson(),
        offset=np.log(df["exposure"]),
    ).fit()


def glm_rate(res, df: pd.DataFrame) -> np.ndarray:
    return np.asarray(res.predict(df, offset=np.zeros(len(df))))


def lr_test(df: pd.DataFrame, terms: dict, drop: str) -> dict:
    full, red = fit_glm(df, terms), fit_glm(df, {k: v for k, v in terms.items() if k != drop})
    from scipy import stats

    stat, ddf = 2 * (full.llf - red.llf), full.df_model - red.df_model
    return {
        "term": drop,
        "lr_stat": float(stat),
        "df": int(ddf),
        "p_value": float(stats.chi2.sf(stat, ddf)),
    }


def relativity_table(res, terms: dict) -> list[dict]:
    ci = res.conf_int()
    rows = []
    for t, base in terms.items():
        rows.append({"factor": t, "level": base, "relativity": 1.0, "low": 1.0, "high": 1.0})
        for name in res.params.index:
            if name.startswith(f"C({t},"):
                rows.append(
                    {
                        "factor": t,
                        "level": name.split("[T.")[1][:-1],
                        "relativity": float(np.exp(res.params[name])),
                        "low": float(np.exp(ci.loc[name, 0])),
                        "high": float(np.exp(ci.loc[name, 1])),
                    }
                )
    return rows


def _lgbm_rate(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> np.ndarray:
    def design(d):
        return pd.DataFrame(
            {c: pd.Categorical(d[c], categories=sorted(train[c].unique())) for c in cols}
        )

    base = np.log(train.claims.sum() / train.exposure.sum())
    m = lgb.LGBMRegressor(
        objective="poisson",
        learning_rate=0.03,
        n_estimators=300,
        num_leaves=7,
        min_child_samples=500,
        reg_lambda=5.0,
        verbose=-1,
        random_state=cfg.RANDOM_STATE,
    )
    m.fit(design(train), train.claims, init_score=np.log(train.exposure) + base)
    tr = np.exp(m.predict(design(train), raw_score=True) + base)
    balance = train.claims.sum() / np.sum(tr * train.exposure)
    return np.exp(m.predict(design(test), raw_score=True) + base) * balance


def cross_validate(
    df: pd.DataFrame, terms: dict, reduced: dict | None = None, gbm: bool = False, repeats: int = 3
) -> dict:
    """Out-of-fold claim frequency, 5 folds repeated `repeats` times; mean deviance and Gini over
    repeats."""
    y, e = df["claims"].to_numpy(), df["exposure"].to_numpy()
    models = (
        ["homogeneous", "glm"] + (["glm_reduced"] if reduced else []) + (["gbm"] if gbm else [])
    )
    out = {m: {"poisson_deviance": [], "gini": []} for m in models}
    last = None
    for r in range(repeats):
        oof = pd.DataFrame(index=df.index, columns=models, dtype=float)
        for tr, te in KFold(cfg.N_FOLDS, shuffle=True, random_state=cfg.RANDOM_STATE + r).split(
            df
        ):
            train, test = df.iloc[tr], df.iloc[te]
            oof.loc[test.index, "homogeneous"] = train.claims.sum() / train.exposure.sum()
            oof.loc[test.index, "glm"] = glm_rate(fit_glm(train, terms), test)
            if reduced:
                oof.loc[test.index, "glm_reduced"] = glm_rate(fit_glm(train, reduced), test)
            if gbm:
                oof.loc[test.index, "gbm"] = _lgbm_rate(train, test, list(terms))
        for m in models:
            out[m]["poisson_deviance"].append(mtr.poisson_deviance(y, e, oof[m]))
            out[m]["gini"].append(mtr.gini(y, e, oof[m]) if m != "homogeneous" else 0.0)
        last = oof
    summary = {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in out.items()}
    summary["bootstrap_glm_gini"] = gini_ci(y, e, last["glm"])
    if gbm:
        summary["bootstrap_gbm_minus_glm"] = mtr.bootstrap_gini_diff(
            y, e, last["glm"], last["gbm"], n=300
        )
    return summary


def gini_ci(y, exposure, rate, n: int = 300) -> dict:
    """Policy bootstrap of the out-of-fold Gini (95 % interval)."""
    rng = np.random.default_rng(cfg.RANDOM_STATE)
    y, e, r = map(np.asarray, (y, exposure, rate))
    draws = [
        mtr.gini(y[i], e[i], r[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))
    ]
    return {
        "gini": float(mtr.gini(y, e, r)),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
    }


def one_way(df: pd.DataFrame, rate: np.ndarray, factor: str) -> list[dict]:
    t = (
        df.assign(expected=rate * df["exposure"])
        .groupby(factor, observed=True)
        .agg(exposure=("exposure", "sum"), claims=("claims", "sum"), expected=("expected", "sum"))
    )
    t["observed_freq"], t["expected_freq"] = t.claims / t.exposure, t.expected / t.exposure
    return t.reset_index().to_dict(orient="records")


def summary_block(df: pd.DataFrame) -> dict:
    n = float(df["claims"].sum())
    return {
        "policies": int(len(df)),
        "policy_years": float(df["exposure"].sum()),
        "claims": n,
        "frequency": n / float(df["exposure"].sum()),
        "credibility_z": float(min(1.0, np.sqrt(n / FULL_CREDIBILITY_CLAIMS))),
    }


def run() -> dict:
    download()
    out = {"source_commit": cfg.CAS_COMMIT}

    mc, dropped = load_motorcycle()
    res = fit_glm(mc, MC_TERMS)
    reduced = {k: v for k, v in MC_TERMS.items() if k not in ("bonus", "gender")}
    out["motorcycle"] = {
        "data": {
            **summary_block(mc),
            "dropped": dropped,
            "claims_with_amount": int((mc["amount"] > 0).sum()),
            "median_claim_amount_sek": float(mc.loc[mc["amount"] > 0, "amount"].median()),
        },
        "lr_tests": [lr_test(mc, MC_TERMS, t) for t in MC_TERMS],
        "relativities": relativity_table(res, MC_TERMS),
        "cv": cross_validate(mc, MC_TERMS, reduced=reduced, gbm=True),
        "one_way": {
            f: one_way(mc, glm_rate(res, mc), f)
            for f in ("area", "owner_age", "vehicle_age", "bonus")
        },
    }

    sg = load_singapore()
    res_sg = fit_glm(sg, SG_TERMS)
    out["singapore"] = {
        "data": {
            **summary_block(sg),
            "share_private_car": float((sg.vehicle_type == "private car").mean()),
        },
        "lr_tests": [lr_test(sg, SG_TERMS, t) for t in SG_TERMS],
        "relativities": relativity_table(res_sg, SG_TERMS),
        "cv": cross_validate(sg, SG_TERMS, repeats=5),
        "one_way": {f: one_way(sg, glm_rate(res_sg, sg), f) for f in ("ncd", "vehicle_age")},
    }
    cfg.REGIONAL_METRICS_PATH.write_text(json.dumps(out, indent=1, default=float))
    for k in ("motorcycle", "singapore"):
        print(
            k,
            json.dumps(
                {
                    "data": out[k]["data"],
                    "cv": out[k]["cv"],
                    "lr": [(t["term"], round(t["p_value"], 4)) for t in out[k]["lr_tests"]],
                },
                default=float,
                indent=1,
            ),
        )
    return out


if __name__ == "__main__":
    run()
