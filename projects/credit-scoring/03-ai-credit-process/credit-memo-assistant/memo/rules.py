"""The policy as code: the recommendation and the clauses behind it. The drafting tool only explains this."""

from dataclasses import dataclass, field

from . import config

APPROVE = "Approve increase"
DECLINE = "Decline increase"
DECLINE_REDUCE = "Decline increase, reduce limit"
REFER = "Refer to senior analyst"


@dataclass
class Decision:
    recommendation: str
    new_limit: float
    reasons: list = field(default_factory=list)  # (reason, clause) pairs

    @property
    def clauses(self) -> list:
        return list(dict.fromkeys(c for _, c in self.reasons))


def decide(f: dict) -> Decision:
    band = (f"risk band {f['band']} (PD {100 * f['pd']:.1f} %)", "CP-2.1")
    if f["months_late_now"] >= 1:
        d = Decision(DECLINE, f["limit"], [(f"{f['months_late_now']} month(s) late on the latest statement", "CP-4.1")])
    elif f["worst_months_late_6m"] >= 2:
        d = Decision(
            DECLINE,
            f["limit"],
            [(f"a payment {f['worst_months_late_6m']} months late in the last six statements", "CP-3.1")],
        )
    elif f["band"] == "high":
        d = Decision(DECLINE, f["limit"], [("high risk band: no increase", "CP-3.2")])
    elif f["high_use_3m"]:
        d = Decision(
            REFER, f["limit"], [("more than 90 % of the limit used in each of the last three statements", "CP-3.3")]
        )
    else:
        cap = min(f["limit"] * (1 + config.MAX_INCREASE), config.MAX_LIMIT)
        new = min(f["requested_limit"], cap)
        el = f"expected loss {100 * f['el_share_requested']:.1f} % of the requested limit"
        if new <= f["limit"]:
            return Decision(DECLINE, f["limit"], [("the limit is already at the policy maximum", "CP-3.4"), band])
        if f["el_share_requested"] > config.MAX_EL_SHARE:
            return Decision(DECLINE, f["limit"], [(el + ", above the 4 % maximum", "CP-3.5"), band])
        return Decision(
            APPROVE,
            new,
            [
                (band[0], "CP-2.1"),
                ("no payment two or more months late", "CP-3.1"),
                (el + ", within the 4 % maximum", "CP-3.5"),
                ("increase within 50 % of the limit and NT$ 800,000", "CP-3.4"),
            ],
        )
    if f["band"] == "high":
        reduced = round(f["balance"] * (1 + config.REDUCE_TO_BALANCE_PLUS), -3)
        if reduced < f["limit"]:
            d.recommendation, d.new_limit = DECLINE_REDUCE, reduced
            d.reasons.append(("reduce the open limit to the balance plus 10 % before it can be drawn", "CP-4.2"))
    if "CP-2.1" not in d.clauses:
        d.reasons.append(band)
    return d
