"""Validate the three tools of parts 01 and 03 and write the fit-for-use decision."""

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from governance import config, decision, llm_checks, model_checks  # noqa: E402

sys.path.insert(0, str(config.MEMO))
from memo import drafter, facts, policy, verify  # noqa: E402
from src.credit import config as c1  # noqa: E402  (part 01, put on the path by memo.facts)
from src.credit import features as F1  # noqa: E402
from src.credit import scorecard as S1  # noqa: E402

BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#1F2328", "#8c8c8c"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "figure.dpi": 130,
    }
)
ST = config.STANDARDS
NAMES = {"SEX": "sex", "MARRIAGE": "marital status", "EDUCATION": "education", "AGE": "age"}
_spec = importlib.util.spec_from_file_location("memo_run_all", config.MEMO / "scripts" / "run_all.py")
memo_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(memo_run)


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def credit_model() -> dict:
    m1 = load(config.PART1 / "reports" / "metrics.json")
    m2 = load(config.PART2 / "reports" / "metrics.json")
    f = facts.build()
    groups = model_checks.group_table(f, config.APPROVE_BELOW_PD, ST["min_group_share"])
    groups.to_csv(config.TABLES / "fairness_by_group.csv", index=False)

    # stability: scores of training vs test accounts, and the loan book's grade mix 2013 -> 2014
    A = F1.build(F1.load())
    y = A[c1.TARGET].to_numpy()
    tr, te = train_test_split(A.index, test_size=c1.TEST_SIZE, stratify=y, random_state=c1.SEED)
    sc = S1.fit_scorecard(A.loc[tr, F1.FEATURES], y[A.index.get_indexer(tr)])
    psi_score = model_checks.psi(sc.score(A.loc[tr]), sc.score(A.loc[te]))
    loans = pd.read_csv(
        config.CS / "data" / "raw" / "lending_club_36m_2013_2014.csv.gz", usecols=["grade", "origination_date"]
    )
    yr = loans.origination_date.str[:4]
    psi_grade = model_checks.psi_categorical(loans.grade[yr == "2013"], loans.grade[yr == "2014"])

    # explainability: reason codes for the accounts in the high risk band
    points = pd.read_csv(config.PART1 / "outputs" / "tables" / "scorecard_points.csv")
    declined = A.loc[te][sc.predict_pd(A.loc[te]) >= config.APPROVE_BELOW_PD]
    reasons = model_checks.reason_codes(points, declined[sc.features])
    reason_share = reasons.reason_1.value_counts(normalize=True)
    reason_share.rename("share_of_high_risk_accounts").to_csv(config.TABLES / "primary_reason_codes.csv")
    monotonic = all(
        (np.all(np.diff(t.sort_values("to").points) >= 0) or np.all(np.diff(t.sort_values("to").points) <= 0))
        for _, t in points.groupby("feature")
    )

    cal = pd.read_csv(config.PART1 / "outputs" / "tables" / "calibration_test.csv", header=[0, 1], index_col=0)
    cal_gap = float((cal["scorecard"]["predicted_pd"] - cal["scorecard"]["observed_rate"]).abs().max())
    judged = groups[groups.judged]
    air = judged.groupby("characteristic").adverse_impact_ratio.min()
    gcal = float(judged.calibration_gap.abs().max())
    thin = groups[~groups.judged]
    bt = m2["ecl"]["backtest_out_of_sample"]

    # figure: approval rate by group
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    for ax, (attr, t) in zip(axes, groups.groupby("characteristic", sort=False)):
        ax.bar(
            t.group,
            100 * t.approval_rate,
            width=0.6,
            color=[
                GREY if not j else ORANGE if r < ST["adverse_impact_min"] else BLUE
                for r, j in zip(t.adverse_impact_ratio, t.judged)
            ],
        )
        ax.axhline(100 * t[t.judged].approval_rate.max() * ST["adverse_impact_min"], color=INK, ls="--", lw=1)
        ax.set_title(NAMES[attr].capitalize(), loc="left", fontsize=11)
        ax.tick_params(axis="x", rotation=30, labelsize=8.5)
        for i, v in enumerate(t.approval_rate):
            ax.text(i, 100 * v + 1.5, f"{100 * v:.0f}", ha="center", fontsize=8.5)
    axes[0].set_ylabel("accounts outside the high risk band (%)")
    fig.suptitle(
        "Approval by group against four-fifths of the best group (dashed); grey: under 5 % of accounts, not judged",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(config.FIGURES / "01_fairness.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "gini_test": m1["pd_ead"]["scorecard"]["gini_test"],
        "gini_train": m1["pd_ead"]["scorecard"]["gini_train"],
        "calibration_gap_max": cal_gap,
        "adverse_impact_min": air.round(4).to_dict(),
        "group_calibration_gap_max": gcal,
        "not_judged_groups": {f"{NAMES[r.characteristic]} {r.group}": int(r.accounts) for r in thin.itertuples()},
        "adverse_impact_min_all_groups": float(
            groups.groupby("characteristic").approval_rate.agg(lambda r: r.min() / r.max()).min()
        ),
        "psi_score_train_test": psi_score,
        "psi_grade_2013_2014": psi_grade,
        "pd_drift_out_of_time": m1["lgd_pricing_profit"]["el_out_of_time"]["under_prediction"],
        "ecl_backtest_gap": bt["realised_loss_12m_stage1_plus_delinquent"] / bt["ecl_allowance"] - 1,
        "points_monotonic": monotonic,
        "primary_reasons": reason_share.round(4).to_dict(),
        "excluded_characteristics": m1["pd_ead"]["excluded_characteristics"],
    }


def memo_assistant() -> dict:
    m3 = load(config.MEMO / "reports" / "metrics.json")
    clauses = policy.load()
    sample = facts.build().sample(400, random_state=config.SEED).reset_index(drop=True)
    cs = memo_run.cases(sample, seed=config.SEED)
    for c in cs:
        c["memo"] = drafter.TemplateDrafter().draft(c["payload"])
    rt = llm_checks.red_team(cs, verify.check, clauses, seed=config.SEED)
    pd.DataFrame(rt).T.to_csv(config.TABLES / "memo_red_team.csv")

    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    names = list(rt)
    vals = [rt[k]["caught"] for k in names]
    colors = [
        GREY if k.startswith("clean") else BLUE if v >= ST["fault_detection_min"] else ORANGE
        for k, v in zip(names, vals)
    ]
    ax.barh(names[::-1], 100 * np.array(vals[::-1]), color=colors[::-1], height=0.6)
    for i, v in enumerate(vals[::-1]):
        ax.text(100 * v + 1, i, f"{100 * v:.0f} %", va="center", fontsize=9.5)
    ax.axvline(100 * ST["fault_detection_min"], color=INK, ls="--", lw=1)
    ax.set_xlim(0, 112)
    ax.set_xlabel("broken memos rejected by the checks (%); last bar: correct memos passed")
    ax.set_title("Red team: faults a drafting model can make, and what the checks catch", loc="left")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "02_memo_red_team.png", bbox_inches="tight")
    plt.close(fig)
    return {
        "template_pass_rate": m3["verification"]["template"]["passed"],
        "red_team": rt,
        "injection_flagged": m3["note_screening"]["injection_flagged"],
        "benign_flagged": m3["note_screening"]["benign_flagged"],
        "redaction_ok": m3["redaction_ok"],
        "retrieval_recall_at_4": m3["retrieval_recall_at_4"],
        "chat_model_evaluated": m3["chat_model_run"],
        "chat_model": m3.get("chat_model", ""),
        "chat": m3["verification"].get("chat model", {}),
    }


def main() -> None:
    for p in (config.FIGURES, config.TABLES, config.REPORTS):
        p.mkdir(parents=True, exist_ok=True)
    out = {
        "credit_model": credit_model(),
        "memo_assistant": memo_assistant(),
        "document_detection": load(config.DOCS / "reports" / "metrics.json"),
    }
    out["decisions"] = decision.decide(out)
    (config.REPORTS / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    (config.REPORTS / "validation_report.md").write_text(decision.report(out))
    print(json.dumps(out["decisions"], indent=1))


if __name__ == "__main__":
    main()
