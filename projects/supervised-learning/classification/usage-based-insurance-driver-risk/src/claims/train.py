"""Run the whole claims-pricing study, save the models and every reported number.

Usage (from the project root):  python -m src.claims.train
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.claims import data as D, metrics as M, models as MD, pricing_id as P, settings as S, tariff as T

PHYD = S.FEATURE_SETS["+ behaviour (PHYD)"]
GBM_SPECS = {
    "gbm traditional": S.TRADITIONAL,
    "gbm + usage (PAYD)": S.FEATURE_SETS["+ usage (PAYD)"],
    "gbm + behaviour (PHYD)": PHYD,
    "gbm + behaviour, no gender": [c for c in PHYD if c != "insured_sex"],
    "gbm indonesia-feasible": S.INDONESIA_FEASIBLE,
}
MODEL_NAMES = ["glm traditional", "glm telematics", *GBM_SPECS, "boosted glm"]
OOF_PATH = config.PROJECT_ROOT / "data" / "processed" / "claims_oof_predictions.parquet"


def fit_frequency_models(train_full: pd.DataFrame, groups) -> dict:
    """All frequency models on one training set. GBMs early-stop on a cluster-grouped validation split."""
    tr, va = D.inner_split(train_full, groups)
    m = {"glm traditional": MD.fit_poisson_glm(train_full, S.GLM_TRADITIONAL),
         "glm telematics": MD.fit_poisson_glm(train_full, S.GLM_TELEMATICS)}
    for name, feats in GBM_SPECS.items():
        m[name] = MD.PoissonGBM(feats).fit(tr, va)
    # GLM boosted by LightGBM: the trees only learn what the telematics GLM misses
    # (Gao, Wang & Wüthrich 2021; the CANN idea of Wüthrich & Merz, used for telematics by Duval et al. 2024).
    m["_base glm"] = MD.fit_poisson_glm(tr, S.GLM_TELEMATICS)
    m["boosted glm"] = MD.PoissonGBM(PHYD).fit(tr, va, base_train=MD.glm_rate(m["_base glm"], tr),
                                               base_valid=MD.glm_rate(m["_base glm"], va))
    return m


def predict_rate(models: dict, name: str, df: pd.DataFrame) -> np.ndarray:
    mod = models[name]
    if name.startswith("glm"):
        return MD.glm_rate(mod, df)
    if name == "boosted glm":
        return mod.predict(df, base=MD.glm_rate(models["_base glm"], df))
    return mod.predict(df)


def fit_severity(train_full: pd.DataFrame, groups):
    cl = train_full[(train_full.nb_claim > 0) & (train_full.amt_claim > 0)].reset_index(drop=True)
    g = np.asarray(groups)[((train_full.nb_claim > 0) & (train_full.amt_claim > 0)).to_numpy()]
    tr, va = D.inner_split(cl, g)
    glm = MD.fit_gamma_glm(cl, S.GLM_TRADITIONAL)
    gbm = MD.PoissonGBM(PHYD, objective="gamma", params=dict(num_leaves=7, min_child_samples=100)).fit(
        tr, va, target="severity", weight="nb_claim")
    return {"glm": glm, "gbm": gbm, "mean": float(np.average(cl.severity, weights=cl.nb_claim))}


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
        models = fit_frequency_models(trf, clusters[a])
        out[name] = {"knn5_auc": M.knn_leakage_auc(Z[a], claim[a], Z[b], claim[b])}
        for n in ("glm telematics", "gbm + behaviour (PHYD)"):
            out[name][n] = M.frequency_report(tef.nb_claim, tef.exposure, predict_rate(models, n, tef))
    return out


def run():
    D.download()
    df = D.load_policies()
    clusters = D.assign_clusters(df)
    df["cluster"] = clusters
    res = {"data": {"policies": len(df), "clusters": S.N_CLUSTERS, "folds": S.N_FOLDS,
                    "claim_frequency_per_year": float(df.nb_claim.sum() / df.exposure.sum()),
                    "policies_with_claim": int((df.nb_claim > 0).sum()), "claims": int(df.nb_claim.sum()),
                    "claims_without_amount": int(df.claim_without_amount.sum()),
                    "event_rate_capped": int(df.event_rate_capped.sum())}}
    res["evaluation_design"] = evaluation_design(df, clusters)

    # ---------------------------------------------------------------- grouped cross-validation, out-of-fold
    oof = pd.DataFrame(index=df.index)
    oof_sev = pd.DataFrame(index=df.index, columns=["sev_glm", "sev_gbm"], dtype=float)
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
        oof_sev.loc[b, "sev_glm"] = MD.glm_rate(sev["glm"], tef)
        oof_sev.loc[b, "sev_gbm"] = sev["gbm"].predict(tef)
        oof_sev.loc[b, "sev_null"] = sev["mean"]
        print(f"fold {k} done")
    pf = pd.DataFrame(per_fold)
    summary = pf.groupby("model")[["poisson_deviance", "gini", "predicted_over_observed"]].agg(["mean", "std"])
    res["frequency_cv"] = {n: {f"{m}_{s}": float(summary.loc[n, (m, s)])
                               for m in ("poisson_deviance", "gini", "predicted_over_observed") for s in ("mean", "std")}
                           | {"trees_median": int(np.median(trees[n])) if n in trees else None}
                           for n in MODEL_NAMES}
    gbm_like = [n for n in MODEL_NAMES if not n.startswith("glm")]
    final = min(gbm_like, key=lambda n: res["frequency_cv"][n]["poisson_deviance_mean"])
    res["final_frequency_model"] = final

    y, e, g = df.nb_claim, df.exposure, clusters
    res["frequency_bootstrap"] = {
        "telematics glm vs traditional glm": M.bootstrap_gini_diff(y, e, oof["glm traditional"], oof["glm telematics"], g),
        f"{final} vs traditional glm": M.bootstrap_gini_diff(y, e, oof["glm traditional"], oof[final], g),
        f"{final} vs telematics glm": M.bootstrap_gini_diff(y, e, oof["glm telematics"], oof[final], g),
        "gbm no gender vs gbm with gender": M.bootstrap_gini_diff(
            y, e, oof["gbm + behaviour (PHYD)"], oof["gbm + behaviour, no gender"], g),
        "indonesia-feasible vs full": M.bootstrap_gini_diff(
            y, e, oof["gbm + behaviour (PHYD)"], oof["gbm indonesia-feasible"], g)}

    # ---------------------------------------------------------------- severity and pure premium (out-of-fold)
    has = (df.nb_claim > 0) & (df.amt_claim > 0)
    cl = df[has]
    res["severity_cv"] = {"claims_policies": int(has.sum()),
                          **{n: M.gamma_deviance(cl.severity, cl.nb_claim, oof_sev.loc[has, c])
                             for n, c in (("null", "sev_null"), ("gamma glm traditional", "sev_glm"),
                                          ("gbm gamma all features", "sev_gbm"))}}
    sev_col = min(("sev_glm", "sev_gbm"), key=lambda c: M.gamma_deviance(cl.severity, cl.nb_claim, oof_sev.loc[has, c]))
    pp_trad = oof["glm traditional"] * oof_sev["sev_glm"]
    pp_final = oof[final] * oof_sev[sev_col]
    loss = df.amt_claim.to_numpy()
    res["pure_premium_cv"] = {"severity_model": sev_col, "gini_traditional": M.gini(loss, e, pp_trad),
                              "gini_final": M.gini(loss, e, pp_final),
                              "bootstrap_final_minus_traditional": M.bootstrap_gini_diff(loss, e, pp_trad, pp_final, g)}

    # ---------------------------------------------------------------- gender (Verbelen et al. 2018)
    final_models = fit_frequency_models(df, clusters)
    res["gender_lr_test"] = {
        "traditional": MD.lr_test(final_models["glm traditional"],
                                  MD.fit_poisson_glm(df, S.GLM_TRADITIONAL.replace("C(insured_sex) + ", ""))),
        "telematics": MD.lr_test(final_models["glm telematics"],
                                 MD.fit_poisson_glm(df, S.GLM_TELEMATICS.replace("C(insured_sex) + ", "")))}

    # ---------------------------------------------------------------- Indonesia business case (out-of-fold)
    cs = P.cross_subsidy(pp_final, loss, e)
    wb = P.within_band(pp_final, loss, e)
    adv = P.adverse_selection(pp_final, loss, e)
    res["indonesia"] = {"ojk_band": S.OJK_BAND, "sum_insured_idr": S.EXAMPLE_SUM_INSURED_IDR,
                        "claims_ratio": S.MARKET_CLAIMS_RATIO,
                        "flat_lr_by_quintile": cs["loss_ratio"].round(4).tolist(),
                        "within_band_lr_by_quintile": wb["lr_banded"].round(4).tolist(),
                        "within_band_premium_change": wb["premium_change"].round(4).tolist(),
                        "adverse_selection": adv.round(4).to_dict(orient="records")}
    glm_tel = final_models["glm telematics"]
    base = MD.glm_rate(glm_tel, df)
    top = P.risk_percentile(pp_final) >= 0.8
    coach = {}
    for cut in (0.1, 0.2, 0.3):
        d2 = df.copy()
        for c in ("brake_08miles", "accel_08miles"):
            d2.loc[top, c] = d2.loc[top, c] * (1 - cut)
        red = 1 - (MD.glm_rate(glm_tel, d2) * e).sum() / (base * e).sum()
        coach[f"{int(cut * 100)}%"] = {"portfolio_claim_reduction": float(red),
                                       "rupiah_per_1T_premium": float(P.rupiah_impact(red))}
    res["indonesia"]["coaching_what_if"] = coach

    # ---------------------------------------------------------------- save
    oof = oof.assign(policy_id=df.policy_id, cluster=clusters, exposure=e, nb_claim=y, amt_claim=loss,
                     sev_glm=oof_sev["sev_glm"], sev_gbm=oof_sev["sev_gbm"], pp_traditional=pp_trad,
                     pp_final=pp_final)
    OOF_PATH.parent.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(OOF_PATH, index=False)
    sev_all = fit_severity(df, clusters)
    lite = lambda m: MD.GLMLite(m) if not isinstance(m, MD.PoissonGBM) else m  # noqa: E731
    keep = {k: lite(final_models[k]) for k in ("glm traditional", "glm telematics", final)}
    if final == "boosted glm":
        keep["_base glm"] = lite(final_models["_base glm"])
    sev_keep = {"glm": MD.GLMLite(sev_all["glm"]), "mean": sev_all["mean"]} | (
        {"gbm": sev_all["gbm"]} if sev_col == "sev_gbm" else {})
    joblib.dump({"models": keep, "final": final, "severity": sev_keep, "severity_model": sev_col,
                 "metadata": {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              "source": S.DATA_URL, "sha256": S.DATA_SHA256}}, S.FREQ_MODEL_PATH, compress=3)
    T.export_card(glm_tel, base, extra={"ojk_band": S.OJK_BAND, "miles_to_km": S.MILES_TO_KM})
    res["relativities"] = MD.relativities(glm_tel).round(4).reset_index(names="term").to_dict(orient="records")
    pf.to_csv(config.REPORTS_DIR / "pricing_cv_folds.csv", index=False)
    S.METRICS_PATH.write_text(json.dumps(res, indent=2, default=float))
    return res


if __name__ == "__main__":
    r = run()
    for n, v in r["frequency_cv"].items():
        print(f"{n:30s} dev {v['poisson_deviance_mean']:.4f}±{v['poisson_deviance_std']:.4f}  "
              f"gini {v['gini_mean']:.3f}±{v['gini_std']:.3f}  p/o {v['predicted_over_observed_mean']:.2f}")
    print(json.dumps({k: r[k] for k in ("final_frequency_model", "evaluation_design", "pure_premium_cv",
                                        "severity_cv", "gender_lr_test")}, indent=1, default=float))
