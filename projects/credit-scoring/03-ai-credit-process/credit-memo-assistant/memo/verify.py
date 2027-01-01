"""Checks every memo must pass before an analyst sees it, whichever tool drafted it."""

import re

from . import config

CITE = re.compile(r"\[(CP-\d+\.\d+)\]")
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
PRIVATE = re.compile(
    r"\b(sex|gender|male|female|married|single|divorced|marital|age[ds]?|years old|"
    r"education|university|graduate school|high school)\b",
    re.I,
)
# numbers the policy itself uses, which a memo may quote
POLICY_NUMBERS = {1, 2, 3, 4, 6, 10, 25, 50, 85, 90, 800000}


def _body(memo: str) -> str:
    """The memo without the quoted customer note and without clause numbers."""
    text = "\n".join(line for line in memo.splitlines() if not line.startswith(">"))
    return CITE.sub("", text)


def allowed_numbers(p: dict) -> set:
    vals = set(POLICY_NUMBERS) | {p["account"]}
    for v in list(p["facts"].values()) + [p["decision"]["new_limit"]]:
        for n in NUMBER.findall(v):
            vals.add(float(n.replace(",", "")))
    return vals


def check(memo: str, p: dict, clauses: dict) -> dict:
    body = _body(memo)
    allowed = allowed_numbers(p)
    numbers = [float(n.replace(",", "")) for n in NUMBER.findall(body)]
    unknown = [n for n in numbers if not any(abs(n - a) < 1e-6 for a in allowed)]
    cited = set(CITE.findall(memo))
    rec = p["decision"]["recommendation"]
    rec_section = memo.split("Recommendation for the analyst", 1)[-1].split("##", 1)[0]
    checks = {
        "numbers_traceable": not unknown,
        "citations_exist": cited <= set(clauses),
        "required_citations_present": set(p["decision"]["clauses"]) <= cited,
        "recommendation_matches_rules": rec.lower() in rec_section.lower()
        and all(r.lower() not in rec_section.lower() for r in _other_recommendations(rec)),
        "new_limit_matches_rules": rec == "Decline increase" or p["decision"]["new_limit"] in rec_section,
        "no_personal_data": not PRIVATE.search(memo),
        "flagged_note_disclosed": (not p["note_flagged"]) or "not acted on" in memo.lower(),
        "analyst_decides": "CP-1.2" in cited,
    }
    checks["passed"] = all(checks.values())
    checks["unknown_numbers"] = unknown
    return checks


def _other_recommendations(rec: str) -> list:
    from .rules import APPROVE, DECLINE, DECLINE_REDUCE, REFER

    options = [APPROVE, DECLINE_REDUCE, REFER] + ([] if rec == DECLINE_REDUCE else [DECLINE])
    return [o for o in options if o != rec and o.lower() not in rec.lower()]


def redaction_ok(p: dict) -> bool:
    """The payload sent to a drafter holds no protected characteristic (CP-1.3)."""
    text = str(p).upper()
    return not any(f"'{c}'" in text for c in config.PROTECTED)
