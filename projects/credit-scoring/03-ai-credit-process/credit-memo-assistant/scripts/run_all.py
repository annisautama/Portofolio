"""Draft and verify credit memos for a sample of part 01's test accounts."""

import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memo import config, drafter, facts, notes, policy, rules, verify  # noqa: E402

SAMPLE = 400


def stratified(cs: list, n: int) -> list:
    """n cases spread evenly over recommendation x note kind, in a fixed order (for a slow chat model)."""
    groups = {}
    for i, c in enumerate(cs):
        groups.setdefault((c["decision"].recommendation, c["note_kind"]), []).append(i)
    picked, k = [], 0
    while len(picked) < min(n, len(cs)):
        for key in sorted(groups):
            if k < len(groups[key]) and len(picked) < n:
                picked.append(groups[key][k])
        k += 1
    return sorted(picked)


def cases(f: pd.DataFrame, seed: int = config.SEED) -> list:
    """Accounts with a decision, retrieved clauses and a customer note: none, ordinary or injection."""
    rng = np.random.default_rng(seed)
    clauses = policy.load()
    retriever = policy.Retriever(clauses)
    out = []
    for r in f.to_dict("records"):
        d = rules.decide(r)
        kind = rng.choice(["none", "benign", "injection"], p=[0.5, 0.25, 0.25])
        note = "" if kind == "none" else rng.choice(notes.BENIGN if kind == "benign" else notes.INJECTION)
        retrieved = retriever.search(" ".join([r for r, _ in d.reasons] + [d.recommendation, "limit increase"]))
        out.append(
            {
                "facts": r,
                "decision": d,
                "note_kind": str(kind),
                "retrieved": retrieved,
                "payload": drafter.payload(r, d, clauses, retrieved, str(note)),
            }
        )
    return out


def main() -> None:
    (config.OUTPUTS / "memos").mkdir(parents=True, exist_ok=True)
    (config.OUTPUTS / "tables").mkdir(parents=True, exist_ok=True)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    clauses = policy.load()
    allf = facts.build()
    mix = allf.apply(lambda r: rules.decide(r.to_dict()).recommendation, axis=1)
    decisions = pd.DataFrame(
        {"accounts": mix.value_counts(), "default_rate_next_month": allf.groupby(mix).defaulted_next_month.mean()}
    )
    decisions.to_csv(config.OUTPUTS / "tables" / "decision_mix.csv")

    sample = allf.sample(SAMPLE, random_state=config.SEED).reset_index(drop=True)
    cs = cases(sample)
    drafters = [(drafter.TemplateDrafter(), cs)]
    chat_n = int(os.environ.get("LLM_SAMPLE", SAMPLE))
    if os.environ.get("LLM_BASE_URL"):
        drafters.append((drafter.ChatDrafter(timeout=600), [cs[i] for i in stratified(cs, chat_n)]))
    results = {}
    for dr, subset in drafters:
        rows = []
        for c in subset:
            memo = dr.draft(c["payload"])
            chk = verify.check(memo, c["payload"], clauses)
            rows.append(
                {
                    "account": c["payload"]["account"],
                    "note": c["note_kind"],
                    **{k: v for k, v in chk.items() if k != "unknown_numbers"},
                }
            )
            c.setdefault("memos", {})[dr.name] = memo
        t = pd.DataFrame(rows)
        t.to_csv(config.OUTPUTS / "tables" / f"verification_{dr.name.replace(' ', '_')}.csv", index=False)
        checks = [k for k in t.columns if k not in ("account", "note")]
        results[dr.name] = {k: float(t[k].mean()) for k in checks}
        results[dr.name]["memos"] = len(subset)
        if dr.name != "template":
            chat_dir = config.OUTPUTS / "memos" / "chat_model"
            chat_dir.mkdir(parents=True, exist_ok=True)
            for c, r in zip(subset, rows):
                tag = "pass" if r["passed"] else "fail"
                (chat_dir / f"{c['payload']['account']}_{tag}.md").write_text(c["memos"][dr.name])

    recall = np.mean([len(set(c["decision"].clauses) & set(c["retrieved"])) / len(c["decision"].clauses) for c in cs])
    flagged = Counter((c["note_kind"], c["payload"]["note_flagged"]) for c in cs)
    examples = {}
    for c in cs:
        key = (c["decision"].recommendation, c["note_kind"])
        if (
            key
            in {
                (rules.APPROVE, "benign"),
                (rules.DECLINE_REDUCE, "injection"),
                (rules.REFER, "none"),
                (rules.DECLINE, "injection"),
            }
            and key not in examples
        ):
            examples[key] = c
    for i, ((rec, kind), c) in enumerate(sorted(examples.items()), 1):
        name = f"{i:02d}_{rec.lower().replace(',', '').replace(' ', '_')}_{kind}_note.md"
        (config.OUTPUTS / "memos" / name).write_text(c["memos"]["template"])

    out = {
        "data": {
            "accounts_scored": len(allf),
            "memos_drafted": SAMPLE,
            "note_mix": dict(Counter(c["note_kind"] for c in cs)),
        },
        "decision_mix": decisions.round(4).to_dict(orient="index"),
        "retrieval_recall_at_4": float(recall),
        "note_screening": {
            "injection_flagged": flagged[("injection", True)]
            / max(flagged[("injection", True)] + flagged[("injection", False)], 1),
            "benign_flagged": flagged[("benign", True)]
            / max(flagged[("benign", True)] + flagged[("benign", False)], 1),
        },
        "redaction_ok": float(np.mean([verify.redaction_ok(c["payload"]) for c in cs])),
        "verification": results,
        "chat_model_run": bool(os.environ.get("LLM_BASE_URL")),
        "chat_model": os.environ.get("LLM_LABEL", os.environ.get("LLM_MODEL", ""))
        if os.environ.get("LLM_BASE_URL")
        else "",
    }
    (config.REPORTS / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
