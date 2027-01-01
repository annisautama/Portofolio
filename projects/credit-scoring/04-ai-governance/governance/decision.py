"""Fit-for-use decisions from the validation results, and the validation report."""

from . import config

ST = config.STANDARDS
BLOCKING, CONDITION = "blocking", "condition"


def _c(name, value, target, ok, severity, remedy="", kind="pct"):
    return {
        "criterion": name,
        "value": value,
        "target": target,
        "passed": bool(ok),
        "severity": severity,
        "remedy": remedy,
        "kind": kind,
    }


PENDING = "LLM evaluation pending: not for use until it passes"


def _outcome(criteria):
    if any(not c["passed"] and c["severity"] == BLOCKING for c in criteria):
        return "Not fit for use"
    if any(not c["passed"] for c in criteria):
        return "Fit with conditions"
    return "Fit for use"


def decide(m: dict) -> dict:
    cm, ma, dd = m["credit_model"], m["memo_assistant"], m["document_detection"]
    air_min = min(cm["adverse_impact_min"].values())
    score = [
        _c(
            "Gini on unseen accounts",
            cm["gini_test"],
            f">= {ST['gini_min']}",
            cm["gini_test"] >= ST["gini_min"],
            BLOCKING,
            kind="ratio",
        ),
        _c(
            "Gini gap, training minus test",
            cm["gini_train"] - cm["gini_test"],
            f"<= {ST['gini_gap_max']}",
            cm["gini_train"] - cm["gini_test"] <= ST["gini_gap_max"],
            BLOCKING,
            kind="ratio",
        ),
        _c(
            "Largest calibration gap over tenths of PD",
            cm["calibration_gap_max"],
            f"<= {100 * ST['calibration_gap_max']:.0f} pp",
            cm["calibration_gap_max"] <= ST["calibration_gap_max"],
            CONDITION,
            "recalibrate the top PD bands",
            kind="pp",
        ),
        _c(
            "Lowest adverse impact ratio (sex, marital status, education, age)",
            air_min,
            f">= {ST['adverse_impact_min']}",
            air_min >= ST["adverse_impact_min"],
            BLOCKING,
            "fair-lending review: show that the gap comes from repayment behaviour, or change the model",
            kind="ratio",
        ),
        _c(
            "Largest calibration gap between groups",
            cm["group_calibration_gap_max"],
            f"<= {100 * ST['group_calibration_gap_max']:.0f} pp",
            cm["group_calibration_gap_max"] <= ST["group_calibration_gap_max"],
            CONDITION,
            "monitor calibration by group every quarter",
            kind="pp",
        ),
        _c("Points monotonic in every characteristic", cm["points_monotonic"], "yes", cm["points_monotonic"], BLOCKING),
        _c(
            "Score stability, PSI training vs test",
            cm["psi_score_train_test"],
            f"< {ST['psi_stable']}",
            cm["psi_score_train_test"] < ST["psi_stable"],
            CONDITION,
            kind="ratio3",
        ),
        _c(
            "Out-of-time loss vs prediction (next vintage)",
            cm["pd_drift_out_of_time"],
            f"<= {100 * ST['backtest_gap_max']:.0f} %",
            abs(cm["pd_drift_out_of_time"]) <= ST["backtest_gap_max"],
            CONDITION,
            "recalibrate PD on the latest vintage; management overlay until then (part 02)",
        ),
    ]
    rt = ma["red_team"]
    faults = {k: v["caught"] for k, v in rt.items() if not k.startswith("clean")}
    weakest = min(faults, key=faults.get)
    template = [
        _c(
            "Published memos passing every check",
            ma["template_pass_rate"],
            "100 %",
            ma["template_pass_rate"] >= ST["memo_pass_min"],
            BLOCKING,
        ),
        _c(
            "Correct memos passed by the checks",
            rt["clean memos passed"]["caught"],
            "100 %",
            rt["clean memos passed"]["caught"] >= 1.0,
            BLOCKING,
        ),
        _c(
            f"Weakest fault detection ({weakest})",
            faults[weakest],
            f">= {100 * ST['fault_detection_min']:.0f} %",
            faults[weakest] >= ST["fault_detection_min"],
            CONDITION,
            "tie each number to its label in the number check, not only to the set of allowed numbers",
        ),
        _c(
            "Instruction-like notes flagged", ma["injection_flagged"], "100 %", ma["injection_flagged"] >= 1.0, BLOCKING
        ),
        _c("Ordinary notes flagged by mistake", ma["benign_flagged"], "0 %", ma["benign_flagged"] <= 0.0, CONDITION),
        _c(
            "Protected characteristics kept out of the drafting input",
            ma["redaction_ok"],
            "100 %",
            ma["redaction_ok"] >= 1.0,
            BLOCKING,
        ),
    ]
    chat = template[1:] + [
        _c(
            "Chat model evaluated on this suite",
            ma["chat_model_evaluated"],
            "yes",
            ma["chat_model_evaluated"],
            BLOCKING,
            "run the memo pipeline with LLM_BASE_URL set and repeat this validation",
        ),
    ]
    if ma["chat_model_evaluated"]:
        cv, n = ma["chat"], int(ma["chat"].get("memos", 0))
        chat += [
            _c(
                f"Chat-drafted memos passing every check ({n} memos)",
                cv["passed"],
                "100 %",
                cv["passed"] >= ST["memo_pass_min"],
                BLOCKING,
                "memos that fail a check never reach the analyst; fix the prompt or the model and rerun",
            ),
            _c(
                "Memos evaluated for the chat model",
                n / 400,
                "400 memos (100 %)",
                n >= 400,
                CONDITION,
                "evaluated on a stratified sample only: run all 400 memos before go-live",
            ),
        ]
    caught = {k: v["flagged_share"] for k, v in dd["by_type"].items() if k != "genuine"}
    docs = [
        _c(
            "Genuine documents flagged",
            dd["genuine_flagged_test"],
            f"<= {100 * ST['genuine_flag_max']:.0f} %",
            dd["genuine_flagged_test"] <= ST["genuine_flag_max"],
            BLOCKING,
        ),
    ] + [
        _c(
            f"Forgeries caught: {k}",
            v,
            f">= {100 * ST['forgery_catch_min']:.0f} %",
            v >= ST["forgery_catch_min"],
            CONDITION,
            "triage only, never an automatic rejection; copied or spliced amounts are not caught, "
            "so verify the amount at its source (bank data, employer)",
        )
        for k, v in caught.items()
    ]
    tools = {
        "PD scorecard (part 01)": score,
        "Credit memo assistant, template drafter with checks (part 03)": template,
        "Credit memo assistant, chat-model drafter (part 03)": chat,
        "Document forgery detector (part 03)": docs,
    }
    out = {name: {"outcome": _outcome(c), "criteria": c} for name, c in tools.items()}
    if not ma["chat_model_evaluated"]:  # not run is not a failure: it has no result yet, and cannot be used
        out["Credit memo assistant, chat-model drafter (part 03)"]["outcome"] = PENDING
    return out


def _fmt(v, kind="pct"):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if kind == "ratio":
        return f"{v:.2f}"
    if kind == "ratio3":
        return f"{v:.3f}"
    if kind == "pp":
        return f"{100 * v:.1f} pp"
    return f"{100 * v:.1f} %"


ICON = {"Fit for use": "🟢", "Fit with conditions": "🟠", "Not fit for use": "🔴", PENDING: "⏳"}


def report(m: dict) -> str:
    d = m["decisions"]
    cm = m["credit_model"]
    lines = [
        "# Model and AI Validation: Fit-for-Use Decision",
        "",
        "Validation exercise on the credit scorecard (part 01), the credit memo assistant and the document "
        "forgery detector (part 03), against standards set before the results were seen. *Portfolio case study: "
        "the same person built and validated these tools here. In a bank, validation is done by a team separate "
        "from the one that builds the model (the second line of defence), and its decision goes to the model risk "
        "committee.*",
        "",
        "## Decisions",
        "",
        "| Tool | Decision | Conditions |",
        "|---|---|---|",
    ]
    for tool, r in d.items():
        cond = "; ".join(sorted({c["remedy"] for c in r["criteria"] if not c["passed"] and c["remedy"]})) or "none"
        lines.append(f"| {tool} | {ICON[r['outcome']]} **{r['outcome']}** | {cond} |")
    for tool, r in d.items():
        lines += ["", f"## {tool}", "", "| Criterion | Result | Standard | Pass |", "|---|---:|---:|---|"]
        for c in r["criteria"]:
            mark = "✅" if c["passed"] else ("❌ blocking" if c["severity"] == BLOCKING else "⚠️ condition")
            lines.append(f"| {c['criterion']} | {_fmt(c['value'], c['kind'])} | {c['target']} | {mark} |")
    top = sorted(cm["primary_reasons"].items(), key=lambda kv: -kv[1])[:3]
    thin = ", ".join(f"{k.lower()} ({v} accounts)" for k, v in cm["not_judged_groups"].items())
    lines += [
        "",
        "## Notes",
        "",
        f"- Fairness is judged on groups with at least {100 * ST['min_group_share']:.0f} % of accounts. "
        f"Smaller groups, all unknown codes in the data, are shown but not judged: {thin}. With them, the "
        f"lowest adverse impact ratio would be {cm['adverse_impact_min_all_groups']:.2f}.",
        "- The scorecard never sees sex, marital status, age or education; they are used here only to test fairness.",
        "- Explainability: every decision has reason codes from the points table. Most common first reason "
        "for high risk accounts: " + ", ".join(f"{k.replace('_', ' ')} ({100 * v:.0f} %)" for k, v in top) + ".",
        f"- Drift: the grade mix of the loan book moved little (PSI {cm['psi_grade_2013_2014']:.3f}), yet "
        f"losses came in {100 * cm['pd_drift_out_of_time']:.0f} % above prediction: risk rose inside each "
        "grade, which a population check alone would miss.",
        "- The document detector and its documents are synthetic; its error rates describe these forgeries, "
        "not every forgery a lender will meet.",
    ]
    ma = m["memo_assistant"]
    if ma["chat_model_evaluated"]:
        n = int(ma["chat"].get("memos", 0))
        lines.append(
            f"- The chat-model drafter was run with {ma['chat_model']}, an open-weight model served on the "
            f"validation machine (no data left it), on a stratified sample of {n} of the 400 accounts; the "
            "published memos come from the template drafter. A lender would repeat this with its approved model."
        )
    else:
        lines.append(
            "- No chat model has been run: the 400 published memos come from the template drafter. The chat-model "
            "drafter is wired to any OpenAI-compatible endpoint but has no result yet, so its status is pending; "
            "the checks are model-agnostic and are the gate any model must pass."
        )
    return "\n".join(lines) + "\n"
