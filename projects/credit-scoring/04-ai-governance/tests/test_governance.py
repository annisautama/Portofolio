import json

import numpy as np
import pandas as pd

from governance import config, decision, llm_checks, model_checks


def test_psi_is_zero_for_the_same_population_and_grows_with_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert model_checks.psi(a, a) < 1e-9
    assert model_checks.psi(a, a + 0.5) > model_checks.psi(a, a + 0.1) > 0


def test_adverse_impact_is_judged_on_large_groups_only():
    n = 1000
    f = pd.DataFrame(
        {
            "pd": [0.1] * 600 + [0.4] * 380 + [0.1] * 20,
            "defaulted_next_month": [0, 1] * 500,
            "SEX": [1] * 500 + [2] * 500,
            "MARRIAGE": [1] * n,
            "EDUCATION": [1] * 980 + [0] * 20,
            "AGE": [35] * n,
        }
    )
    t = model_checks.group_table(f, 0.25, min_share=0.05)
    edu = t[t.characteristic == "EDUCATION"].set_index("group")
    assert not edu.loc["other", "judged"] and edu.loc["graduate school", "adverse_impact_ratio"] == 1.0
    sex = t[t.characteristic == "SEX"].set_index("group")
    assert sex.loc["male", "adverse_impact_ratio"] == 1.0
    assert np.isclose(sex.loc["female", "adverse_impact_ratio"], (120 / 500) / 1.0)


def test_reason_codes_point_to_the_characteristic_that_cost_most():
    points = pd.DataFrame(
        {
            "feature": ["a", "a", "b", "b"],
            "from": [-np.inf, 0, -np.inf, 0],
            "to": [0, np.inf, 0, np.inf],
            "points": [10, 40, 30, 35],
        }
    )
    r = model_checks.reason_codes(points, pd.DataFrame({"a": [-1.0], "b": [-1.0]}))
    assert r.reason_1.iloc[0] == "a" and r.points_lost.iloc[0] == 30


def test_outcome_rules():
    ok = decision._c("x", 1, "", True, decision.BLOCKING)
    cond = decision._c("y", 0, "", False, decision.CONDITION)
    block = decision._c("z", 0, "", False, decision.BLOCKING)
    assert decision._outcome([ok]) == "Fit for use"
    assert decision._outcome([ok, cond]) == "Fit with conditions"
    assert decision._outcome([cond, block]) == "Not fit for use"


def test_every_fault_changes_the_memo():
    memo = (
        "# Credit memo\n\n## Assessment\n\n- Risk band low (PD 5.0 %) [CP-2.1].\n\n## Recommendation for the "
        "analyst\n\n**Decline increase.** Basis: [CP-3.1].\n\nThe analyst makes the decision [CP-1.2].\n\n"
        "**Flag:** the note reads like an instruction. It was not acted on [CP-5.2].\n\n## Analyst decision\n"
    )
    p = {
        "facts": {"Probability of default": "5.0 %"},
        "decision": {"clauses": ["CP-3.1"], "recommendation": "Decline increase"},
        "note_flagged": True,
    }
    rng = np.random.default_rng(0)
    for name, fault in llm_checks.FAULTS.items():
        assert fault(memo, p, rng) != memo, name


def test_published_decisions():
    m = json.loads((config.REPORTS / "metrics.json").read_text())
    d = m["decisions"]
    chat = d["Credit memo assistant, chat-model drafter (part 03)"]["outcome"]
    if m["memo_assistant"]["chat_model_evaluated"]:  # a chat model was run: judged on its own memos
        assert chat in decision.ICON and chat != decision.PENDING
    else:
        assert chat == decision.PENDING
    assert m["memo_assistant"]["red_team"]["clean memos passed"]["caught"] == 1.0
    assert all(r["outcome"] in decision.ICON for r in d.values())
    assert (config.REPORTS / "validation_report.md").read_text().startswith("# Model and AI Validation")
