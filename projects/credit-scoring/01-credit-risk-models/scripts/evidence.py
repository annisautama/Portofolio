"""The scorecard as evidence (notebook 05): WoE and IV with their uncertainty, naive Bayes vs logistic, boosted
stumps as a points scorecard, calibration, and Gini inside a cut-off. Writes tables, one figure and
reports/evidence.json."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.credit import config, woe  # noqa: E402
from src.credit import evidence as E  # noqa: E402
from src.credit import features as F  # noqa: E402
from src.credit import scorecard as S  # noqa: E402

INK, GREY, BLUE, ORANGE, RED = "#1F2A37", "#9AA5B1", "#1F5FA8", "#D9822B", "#B42318"
SMALL_SAMPLES = (300, 1000, 3000)


def main() -> dict:
    A = F.build(F.load())
    y = A[config.TARGET].to_numpy()
    tr, te, ytr, yte = train_test_split(A, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED)
    sc = S.fit_scorecard(tr[F.FEATURES], ytr)
    allb = woe.fit_all(tr[F.FEATURES], ytr)

    # 1. uncertainty in WoE and IV
    iv_rows, woe_tabs = {}, {}
    for f in F.FEATURES:
        iv_rows[f] = E.iv_noise(allb[f], tr[f], ytr)
        woe_tabs[f] = E.woe_table(allb[f], tr[f], ytr)
        iv_rows[f]["bins_without_evidence"] = int((woe_tabs[f].evidence == "no").sum())
    iv_t = pd.DataFrame(iv_rows).T.sort_values("iv", ascending=False)
    iv_t.to_csv(config.TABLES / "iv_with_noise_floor.csv")
    pd.concat(woe_tabs, names=["feature", "bin"]).to_csv(config.TABLES / "woe_with_confidence.csv")
    weakest = iv_t.index[-1]
    rng = np.random.default_rng(config.SEED)
    small = {}
    for n in SMALL_SAMPLES:
        idx = rng.choice(len(tr), n, replace=False)
        b = woe.fit(tr[weakest].iloc[idx], ytr[idx])
        small[n] = E.iv_noise(b, tr[weakest].iloc[idx], ytr[idx])

    # 2. naive Bayes (sum of WoE) vs logistic, and temperature scaling
    Wtr = woe.transform_all(tr[sc.features], sc.binnings)
    Wte = woe.transform_all(te[sc.features], sc.binnings)
    nb_tr, nb_te = E.naive_bayes_logit(Wtr, ytr), E.naive_bayes_logit(Wte, ytr)
    temp = E.temperature(nb_tr, ytr)
    corr = Wtr.corr()
    delinq = ["months_delinquent", "max_delinquency", "current_delinquency"]

    # 3. boosted stumps as a points scorecard
    Xtr, Xte = E.quantile_snap(tr[F.FEATURES], tr), E.quantile_snap(te[F.FEATURES], tr)
    st = E.fit_stumps(Xtr, ytr)
    steps = E.stump_steps(st, F.FEATURES)
    z_te = E.stump_logit(st, steps, Xte)
    assert np.allclose(z_te, st.decision_function(Xte)), "the step functions must reproduce the booster exactly"
    E.stump_points(st, steps, Xtr).to_csv(config.TABLES / "boosted_scorecard_points.csv", index=False)
    ch = S.fit_challenger(tr[F.FEATURES], ytr)

    preds = {
        "Sum of WoE (naive Bayes)": E.sigmoid(nb_te),
        "Sum of WoE, temperature-scaled": temp.predict_proba(nb_te.reshape(-1, 1))[:, 1],
        "WoE logistic scorecard (champion)": sc.predict_pd(te),
        "Boosted stumps scorecard": E.sigmoid(z_te),
        "Gradient boosting (challenger)": ch.predict_proba(te[F.FEATURES])[:, 1],
    }
    comp = pd.DataFrame({k: E.scores(yte, p) for k, p in preds.items()}).T
    comp["additive_points_table"] = ["yes", "yes", "yes", "yes", "no"]
    comp.to_csv(config.TABLES / "evidence_model_comparison.csv")

    # 4. Gini inside the cut-off
    inside = E.gini_inside_cutoff(yte, preds["WoE logistic scorecard (champion)"])
    inside.to_csv(config.TABLES / "gini_inside_cutoff.csv", index=False)

    # figure: WoE with intervals, reliability, Gini inside cut-off
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    f = "utilisation"
    t = woe_tabs[f]
    labels = [f"≤{h:.0%}" if np.isfinite(h) else f">{lo:.0%}" for lo, h in zip(t["from"], t["to"])]
    colors = [BLUE if e == "yes" else GREY for e in t.evidence]
    axes[0].bar(labels, t.woe, color=colors, width=0.6)
    axes[0].errorbar(labels, t.woe, yerr=E.Z95 * t.se, fmt="none", ecolor=INK, capsize=4, lw=1)
    axes[0].axhline(0, color=INK, lw=0.8)
    axes[0].set_title(f"WoE of {f}, 95 % interval\n(grey: interval covers 0, no evidence)", loc="left", fontsize=10)
    for name, col, mk in (
        ("Sum of WoE (naive Bayes)", RED, "^"),
        ("Sum of WoE, temperature-scaled", ORANGE, "s"),
        ("WoE logistic scorecard (champion)", BLUE, "o"),
    ):
        c = S.calibration_table(yte, preds[name])
        axes[1].plot(100 * c.predicted_pd, 100 * c.observed_rate, marker=mk, color=col, lw=1.5, ms=6, label=name)
    axes[1].plot([0, 100], [0, 100], color=GREY, ls="--", lw=1)
    axes[1].set_xlabel("predicted PD (%)")
    axes[1].set_ylabel("observed default rate (%)")
    axes[1].set_title("Adding WoE over-counts correlated evidence", loc="left", fontsize=10)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper left")
    axes[2].plot(100 * inside.approval_rate, inside.gini, marker="o", color=BLUE, lw=2)
    for a, g in zip(inside.approval_rate, inside.gini):
        axes[2].annotate(f"{g:.2f}", (100 * a, g), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    axes[2].invert_xaxis()
    axes[2].set_xlabel("approval rate (%), tighter to the right")
    axes[2].set_ylim(0, 0.6)
    axes[2].set_title("Same model, Gini measured on approved accounts", loc="left", fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "08_scorecard_as_evidence.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    out = {
        "iv": iv_t.round(5).to_dict(orient="index"),
        "iv_small_sample": {"feature": weakest, **{str(n): v for n, v in small.items()}},
        "naive_bayes": {
            "temperature_slope": float(temp.coef_[0][0]),
            "evidence_overcount": float(1 / temp.coef_[0][0]),
            "mean_corr_delinquency_woe": float(corr.loc[delinq, delinq].values[np.triu_indices(3, 1)].mean()),
        },
        "boosted_stumps": {"trees": int(st.n_estimators), "steps": int(sum(len(v[1]) for v in steps.values()))},
        "models": comp.drop(columns="additive_points_table").round(5).to_dict(orient="index"),
        "gini_inside_cutoff": inside.round(4).to_dict(orient="records"),
    }
    (config.REPORTS / "evidence.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=float)[:3000])
