"""The one-page report to the risk committee, written from the computed numbers only."""

ICON = {"Green": "🟢", "Amber": "🟠", "Red": "🔴"}


def pct(x, d=1):
    return f"{100 * x:.{d}f} %"


def money(x):
    return f"US$ {x / 1e6:,.1f} M"


def committee(m: dict) -> str:
    e, s, v = m["ecl"], m["stress"], m["vintage"]
    bt = e["backtest_out_of_sample"]
    under = bt["realised_loss_12m_stage1_plus_delinquent"] / bt["ecl_allowance"] - 1
    reds = [a for a in m["appetite"] if a["status"].startswith("Red")]
    ambers = [a for a in m["appetite"] if a["status"].startswith("Amber")]
    severe = s["Severe: PD x 2, LGD + 5 pp"]
    d13, d14 = v["cum_default_final"]["2013"], v["cum_default_final"]["2014"]

    lines = [
        "# Consumer Loan Book: Report to the Risk Committee",
        "",
        f"Reporting date **{m['data']['reporting_date']}** · book: 36-month consumer loans issued in 2014 · "
        "prepared by Credit Risk. *Portfolio case study on public Lending Club data; appetite limits and scenario "
        "weights are illustrative.*",
        "",
        "## 1. Summary",
        "",
        f"- **Risk is rising by vintage.** Loans issued in 2014 default more than those issued in 2013 "
        f"({pct(d14)} against {pct(d13)} over their life); after 12 months on book the gap is already visible.",
        f"- **The allowance is short.** The PSAK 109 allowance of {money(bt['ecl_allowance'])} was followed by "
        f"{money(bt['realised_loss_12m_stage1_plus_delinquent'])} of loss over the same horizon "
        f"({pct(under)} more). The model is calibrated on 2013 loans and does not see the deterioration.",
        f"- **Appetite:** {len(reds)} metric(s) red, {len(ambers)} amber, "
        f"{len(m['appetite']) - len(reds) - len(ambers)} green.",
        f"- **Stress:** in the severe scenario (PD x 2, LGD + 5 pp) the allowance rises to {money(severe['ecl'])} "
        f"(+{pct(severe['ecl_increase'], 0)}) and ROA falls to {pct(severe['roa'], 2)}.",
        "",
        "## 2. Decisions requested",
        "",
        f"1. Approve a management overlay of {pct(max(under, 0), 0)} on the stage 1 and 2 allowance until the "
        "PD model is recalibrated on 2014 loans.",
        "2. Approve the recalibration of the 12-month and lifetime PD with the most recent vintages, for validation "
        "before the next quarter.",
    ]
    if reds:
        lines.append(
            "3. Agree remediation for the red metrics: "
            + "; ".join(a["metric"] for a in reds)
            + ". Credit Risk proposes to reprice or tighten the cut-off on the grades whose return does not cover "
            "credit loss and cost (see part 01)."
        )
    lines += [
        "",
        "## 3. Risk appetite",
        "",
        "| Metric | Value | Trigger | Limit | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for a in m["appetite"]:
        colour = a["status"].split(":")[0]
        lines.append(
            f"| {a['metric']} | {pct(a['value'], 2)} | {pct(a['trigger'], 1)} | {pct(a['limit'], 1)} | "
            f"{ICON[colour]} {a['status']} |"
        )
    lines += [
        "",
        "## 4. Expected credit loss (PSAK 109)",
        "",
        f"Book: {e['book_loans']:,} loans, balance {money(e['book_balance'])}.",
        "",
        "| Stage | Loans | Balance | ECL | Coverage |",
        "|---|---:|---:|---:|---:|",
    ]
    names = {
        "1": "1 · performing (12-month ECL)",
        "2": "2 · 30-89 days past due (lifetime)",
        "3": "3 · 90+ days past due (lifetime)",
    }
    for k, st in e["stages"].items():
        lines.append(
            f"| {names[str(k)]} | {int(st['loans']):,} | {money(st['balance'])} | {money(st['ecl'])} | "
            f"{pct(st['coverage'])} |"
        )
    sc = e["scenarios"]
    lines += [
        "",
        f"Forward-looking scenarios (weight, PD multiplier): upside {pct(sc['upside']['weight'], 0)} "
        f"x{sc['upside']['pd_multiplier']}, base {pct(sc['base']['weight'], 0)} x{sc['base']['pd_multiplier']}, "
        f"downside {pct(sc['downside']['weight'], 0)} x{sc['downside']['pd_multiplier']}. "
        f"Probability-weighted ECL: **{money(sc['weighted'])}**.",
        "",
        "## 5. Stress test",
        "",
        "| Scenario | ECL | Change | Cost of Credit | ROA |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, st in s.items():
        lines.append(
            f"| {name} | {money(st['ecl'])} | {'+' if st['ecl_increase'] >= 0 else ''}{pct(st['ecl_increase'], 0)} | "
            f"{pct(st['cost_of_credit'], 2)} | {pct(st['roa'], 2)} |"
        )
    wo = m["roll_rates"]["write_off_12m"]
    lines += [
        "",
        "## 6. Early warning from the card book",
        "",
        f"Roll rates on credit card accounts: {pct(m['roll_rates']['flow']['Current -> 1-2 months late'])} of "
        f"current accounts fall 1-2 months behind each month; from 3-5 months late, "
        f"{pct(wo['3-5 months late'])} reach write-off within 12 months against {pct(wo['Current'])} from current. "
        "Collection effort is worth most in the early buckets (see the collection strategy).",
        "",
        "## 7. Method and limits",
        "",
        "- PD: monthly default hazards by grade and months on book from 2013 loans; delinquent loans use the share "
        "that went on to charge-off. LGD by grade from recoveries on 2013 loans. EAD: scheduled balance.",
        "- The data keeps only each loan's last payment, so a loan that fell behind and caught up looks performing: "
        "stage 2 holds only loans that never cured, and the stage 2 share is understated.",
        "- Scenario weights, multipliers and appetite limits are assumptions for illustration.",
    ]
    return "\n".join(lines) + "\n"
