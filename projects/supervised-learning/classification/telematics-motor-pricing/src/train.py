"""Run the whole pricing study, save the models, the tariff and every reported number.

Usage (from the project root):  python -m src.train      (about 4 minutes)
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import actuarial as A, data as D, metrics as M, models as MD, pricing_id as P, sensor as SN, settings as S
from src import tariff as T

PHYD = S.FEATURE_SETS["+ behaviour (PHYD)"]
CHAMPION, CHALLENGER = "glm tariff (champion)", "gbm challenger"
GLM_SPECS = {"glm traditional": S.GLM_TRADITIONAL, "glm telematics": S.GLM_TELEMATICS, CHAMPION: S.GLM_TARIFF}
GBM_SPECS = {
    "gbm traditional": S.TRADITIONAL,
    "gbm + usage (PAYD)": S.FEATURE_SETS["+ usage (PAYD)"],
    "gbm + behaviour (PHYD)": PHYD,
    "gbm + behaviour, no gender": [c for c in PHYD if c != "insured_sex"],
    CHALLENGER: S.INDONESIA_FEASIBLE,           # same information as the champion GLM
}
MODEL_NAMES = [*GLM_SPECS, *GBM_SPECS]


def fit_frequency_models(train_full: pd.DataFrame, groups) -> dict:
    """All frequency models on one training set. GBMs early-stop on a cluster-grouped validation split."""
    tr, va = D.inner_split(train_full, groups)
    m = {n: MD.fit_poisson_glm(train_full, f) for n, f in GLM_SPECS.items()}
    for name, feats in GBM_SPECS.items():
        m[name] = MD.PoissonGBM(feats).fit(tr, va)
    return m


def predict_rate(models: dict, name: str, df: pd.DataFrame) -> np.ndarray:
    return MD.glm_rate(models[name], df) if name in GLM_SPECS else models[name].predict(df)


def fit_severity(train_full: pd.DataFrame, groups) -> dict:
    has = ((train_full.nb_claim > 0) & (train_full.amt_claim > 0)).to_numpy()
    cl = train_full[has].reset_index(drop=True)
    tr, va = D.inner_split(cl, np.asarray(groups)[has])
    return {"glm traditional": MD.fit_gamma_glm(cl, S.SEVERITY_TRADITIONAL),
            "glm tariff": MD.fit_gamma_glm(cl, S.SEVERITY_TARIFF),
            "gbm": MD.PoissonGBM(S.INDONESIA_FEASIBLE, objective="gamma",
                                 params=dict(num_leaves=7, min_child_samples=100)).fit(
                tr, va, target="severity", weight="nb_claim"),
            "mean": float(np.average(cl.severity, weights=cl.nb_claim))}


def evaluation_design(df: pd.DataFrame, clusters) -> dict:
    """Random split vs cluster-grouped split: how much of the apparent skill is the synthetic-data artefact?"""
    Z = D.numeric_matrix(df)
    claim = (df.nb_claim > 0).to_numpy()
    out = {}
    rnd_tr, rnd_te = train_test_split(np.arange(len(df)), test_size=S.TEST_SIZE, random_state=S.RANDOM_STATE,
                                      stratify=claim)
    grp_tr, grp_te = D.grouped_folds(df, clusters)[0]
    for name, (a, b) in {"random split": (rnd_tr, rnd_te), "cluster-grouped split": (grp_tr, grp_te)}.items():
        trf, tef = df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)
        tr, va = D.inner_split(trf, clusters[a])
        models = {CHAMPION: MD.fit_poisson_glm(trf, S.GLM_TARIFF),
                  CHALLENGER: MD.PoissonGBM(GBM_SPECS[CHALLENGER]).fit(tr, va)}
        out[name] = {"knn5_auc": M.knn_leakage_auc(Z[a], claim[a], Z[b], claim[b])}
        for n in models:
            out[name][n] = M.frequency_report(tef.nb_claim, tef.exposure, predict_rate(models, n, tef))
    return out


def sensor_bridge(portfolio: pd.DataFrame) -> dict | None:
    """Rating variables measured from raw POLIDriving trips, placed in the portfolio's distribution."""
    try:
        SN.download()
    except OSError as exc:  # offline: the study still runs
        print("sensor data not available:", exc)
        return None
    drv = SN.driver_rating_variables(SN.load_trips())
    for c in ("brake_08miles", "accel_08miles", "pct_drive_rush_am", "pct_drive_rush_pm", "pct_drive_wkend"):
        drv[f"{c}_portfolio_percentile"] = [float((portfolio[c] <= v).mean()) for v in drv[c]]
    drv.round(4).to_csv(S.DRIVER_VARIABLES_PATH)
    port = portfolio.brake_08miles / S.MILES_TO_KM
    finite = lambda v: None if isinstance(v, float) and not np.isfinite(v) else v  # noqa: E731  (valid JSON)
    rows = [{k: finite(v) for k, v in r.items()} for r in drv.round(4).reset_index().to_dict(orient="records")]
    return {"drivers": rows,
            "portfolio_brakes_per_1000km_median": float(port.median()),
            "portfolio_brakes_per_1000km_p90": float(port.quantile(0.9))}


def run():
    D.download()
    df = D.load_policies()
    clusters = D.assign_clusters(df)
    df["cluster"] = clusters
    res = {"data": {"policies": len(df), "policy_years": float(df.exposure.sum()), "clusters": S.N_CLUSTERS,
                    "folds": S.N_FOLDS, "claim_frequency_per_year": float(df.nb_claim.sum() / df.exposure.sum()),
                    "policies_with_claim": int((df.nb_claim > 0).sum()), "claims": int(df.nb_claim.sum()),
                    "claims_without_amount": int(df.claim_without_amount.sum()),
                    "event_rate_capped": int(df.event_rate_capped.sum())},
           "champion": CHAMPION, "challenger": CHALLENGER}
    res["evaluation_design"] = evaluation_design(df, clusters)

    # ---------------------------------------------------------------- grouped cross-validation, out-of-fold
    oof = pd.DataFrame(index=df.index)
    sev_cols = ["sev_glm_traditional", "sev_glm_tariff", "sev_gbm", "sev_null"]
    oof_sev = pd.DataFrame(index=df.index, columns=sev_cols, dtype=float)
    per_fold, trees = [], {}
    for k, (a, b) in enumerate(D.grouped_folds(df, clusters)):
        trf, tef = df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)
        models = fit_frequency_models(trf, clusters[a])
        for n in MODEL_NAMES:
            r = predict_rate(models, n, tef)
            oof.loc[b, n] = r
            per_fold.append({"fold": k, "model": n, **M.frequency_report(tef.nb_claim, tef.exposure, r)})
            if hasattr(models[n], "best_iteration"):
                trees.setdefault(n, []).append(models[n].best_iteration)
        sev = fit_severity(trf, clusters[a])
        oof_sev.loc[b, "sev_glm_traditional"] = MD.glm_rate(sev["glm traditional"], tef)
        oof_sev.loc[b, "sev_glm_tariff"] = MD.glm_rate(sev["glm tariff"], tef)
        oof_sev.loc[b, "sev_gbm"] = sev["gbm"].predict(tef)
        oof_sev.loc[b, "sev_null"] = sev["mean"]
        print(f"fold {k} done", flush=True)
    pf = pd.DataFrame(per_fold)
    summary = pf.groupby("model")[["poisson_deviance", "gini", "predicted_over_observed"]].agg(["mean", "std"])
    res["frequency_cv"] = {n: {f"{m}_{s}": float(summary.loc[n, (m, s)])
                               for m in ("poisson_deviance", "gini", "predicted_over_observed") for s in ("mean", "std")}
                           | {"trees_median": int(np.median(trees[n])) if n in trees else None}
                           for n in MODEL_NAMES}

    y, e, g = df.nb_claim, df.exposure, clusters
    bd = lambda a, b: M.bootstrap_gini_diff(y, e, oof[a], oof[b], g)  # noqa: E731
    res["frequency_bootstrap"] = {
        "telematics glm vs traditional glm": bd("glm traditional", "glm telematics"),
        "champion vs traditional glm": bd("glm traditional", CHAMPION),
        "champion vs telematics glm (drop gender and credit score)": bd("glm telematics", CHAMPION),
        "challenger vs champion": bd(CHAMPION, CHALLENGER),
        "gbm no gender vs gbm with gender": bd("gbm + behaviour (PHYD)", "gbm + behaviour, no gender")}

    # ---------------------------------------------------------------- severity and pure premium (out-of-fold)
    has = (df.nb_claim > 0) & (df.amt_claim > 0)
    cl = df[has]
    res["severity_cv"] = {"claims_policies": int(has.sum()),
                          **{n: M.gamma_deviance(cl.severity, cl.nb_claim, oof_sev.loc[has, c])
                             for n, c in (("null", "sev_null"), ("gamma glm traditional", "sev_glm_traditional"),
                                          ("gamma glm tariff", "sev_glm_tariff"), ("gbm gamma", "sev_gbm"))}}
    pp = {"traditional": oof["glm traditional"] * oof_sev["sev_glm_traditional"],
          "champion": oof[CHAMPION] * oof_sev["sev_glm_tariff"],
          "challenger": oof[CHALLENGER] * oof_sev["sev_gbm"]}
    loss = df.amt_claim.to_numpy()
    res["pure_premium_cv"] = {f"gini_{k}": M.gini(loss, e, v) for k, v in pp.items()} | {
        "bootstrap_champion_minus_traditional": M.bootstrap_gini_diff(loss, e, pp["traditional"], pp["champion"], g),
        "bootstrap_challenger_minus_champion": M.bootstrap_gini_diff(loss, e, pp["champion"], pp["challenger"], g)}
    dec = M.decile_table(y, e, oof[CHAMPION])
    res["champion_calibration"] = {"obs_over_exp_min": float(dec.obs_over_exp.min()),
                                   "obs_over_exp_max": float(dec.obs_over_exp.max()),
                                   "top_over_bottom_decile": float(dec.observed_freq.iloc[-1] / dec.observed_freq.iloc[0])}

    # ---------------------------------------------------------------- models on all data, gender test
    full = fit_frequency_models(df, clusters)
    res["gender_lr_test"] = {
        "traditional": MD.lr_test(full["glm traditional"],
                                  MD.fit_poisson_glm(df, S.GLM_TRADITIONAL.replace("C(insured_sex) + ", ""))),
        "telematics": MD.lr_test(full["glm telematics"],
                                 MD.fit_poisson_glm(df, S.GLM_TELEMATICS.replace("C(insured_sex) + ", "")))}
    champ = full[CHAMPION]

    # ---------------------------------------------------------------- tariff implementation (actuarial outputs)
    table = A.rating_factor_table(champ, df)
    table.round(4).to_csv(S.RATING_TABLE_PATH, index=False)
    dis = A.dislocation(pp["traditional"], pp["champion"])
    res["dislocation"] = {"off_balance": dis["off_balance"], "off_balance_after_cap": dis["off_balance_after_cap"],
                          "cap": S.DISLOCATION_CAP, "share_up_more_than_10pct": dis["share_up"],
                          "share_down_more_than_10pct": dis["share_down"], "share_capped": dis["share_capped"],
                          "table": dis["table"].round(4).to_dict()}

    # ---------------------------------------------------------------- Indonesia business case (out-of-fold)
    ppc = pp["champion"]
    cs = P.cross_subsidy(ppc, loss, e)
    wb = P.within_band(ppc, loss, e)
    adv = P.adverse_selection(ppc, loss, e)
    res["indonesia"] = {"ojk_band": S.OJK_BAND, "sum_insured_idr": S.EXAMPLE_SUM_INSURED_IDR,
                        "claims_ratio": S.MARKET_CLAIMS_RATIO,
                        "flat_lr_by_quintile": cs["loss_ratio"].round(4).tolist(),
                        "claims_share_riskiest_quintile": float(cs.claims.iloc[-1] / cs.claims.sum()),
                        "premium_share_riskiest_quintile": float(cs.premium.iloc[-1] / cs.premium.sum()),
                        "within_band_lr_by_quintile": wb["lr_banded"].round(4).tolist(),
                        "within_band_premium_change": wb["premium_change"].round(4).tolist(),
                        "adverse_selection": adv.round(4).to_dict(orient="records")}
    base = MD.glm_rate(champ, df)
    top = P.risk_percentile(ppc) >= 0.8
    coach = {}
    for cut in (0.1, 0.2, 0.3):
        d2 = df.copy()
        for c in ("brake_08miles", "accel_08miles"):
            d2.loc[top, c] = d2.loc[top, c] * (1 - cut)
        red = 1 - (MD.glm_rate(champ, d2) * e).sum() / (base * e).sum()
        coach[f"{int(cut * 100)}%"] = {"portfolio_claim_reduction": float(red),
                                       "rupiah_per_1T_premium": float(P.rupiah_impact(red))}
    res["indonesia"]["coaching_what_if"] = coach

    # ---------------------------------------------------------------- raw sensor data -> rating variables
    res["sensor"] = sensor_bridge(df)

    # ---------------------------------------------------------------- save
    oof = oof.assign(policy_id=df.policy_id, cluster=clusters, exposure=e, nb_claim=y, amt_claim=loss,
                     **{c: oof_sev[c] for c in sev_cols}, **{f"pp_{k}": v for k, v in pp.items()})
    S.OOF_PATH.parent.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(S.OOF_PATH, index=False)
    sev_all = fit_severity(df, clusters)
    joblib.dump({"frequency": {"glm traditional": MD.GLMLite(full["glm traditional"]),
                               "glm telematics": MD.GLMLite(full["glm telematics"]),
                               CHAMPION: MD.GLMLite(champ), CHALLENGER: full[CHALLENGER]},
                 "severity": {"glm traditional": MD.GLMLite(sev_all["glm traditional"]),
                              "glm tariff": MD.GLMLite(sev_all["glm tariff"]), "gbm": sev_all["gbm"]},
                 "champion": CHAMPION, "challenger": CHALLENGER,
                 "metadata": {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              "source": S.DATA_URL, "sha256": S.DATA_SHA256}}, S.FREQ_MODEL_PATH, compress=3)
    T.export_card(champ, base, extra={"ojk_band": S.OJK_BAND, "miles_to_km": S.MILES_TO_KM,
                                     "reference_policy": T.reference_policy(df)})
    res["relativities"] = MD.relativities(champ).round(4).reset_index(names="term").to_dict(orient="records")
    res["relativities_telematics_glm"] = MD.relativities(full["glm telematics"]).round(4).reset_index(
        names="term").to_dict(orient="records")
    pf.to_csv(S.METRICS_DIR / "pricing_cv_folds.csv", index=False)
    S.METRICS_PATH.write_text(json.dumps(res, indent=2, default=float))
    return res


if __name__ == "__main__":
    r = run()
    for n, v in r["frequency_cv"].items():
        print(f"{n:30s} dev {v['poisson_deviance_mean']:.4f}±{v['poisson_deviance_std']:.4f}  "
              f"gini {v['gini_mean']:.3f}±{v['gini_std']:.3f}  p/o {v['predicted_over_observed_mean']:.2f}")
    print(json.dumps({k: r[k] for k in ("frequency_bootstrap", "pure_premium_cv", "severity_cv", "dislocation",
                                        "champion_calibration")}, indent=1, default=float)[:4000])
