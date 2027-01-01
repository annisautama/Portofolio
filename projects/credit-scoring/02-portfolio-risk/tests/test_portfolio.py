import json

import numpy as np
import pandas as pd

from portfolio import appetite, book, config, ecl, rollrate, vintage


def _loans():
    # three loans issued Jan 2014: repaid on schedule, charged off after 10 payments, repaid early after 5
    d = pd.DataFrame(
        {
            "loan_number": [1, 2, 3],
            "amount_borrowed": [10000.0] * 3,
            "borrower_rate": [0.12] * 3,
            "installment": [332.14] * 3,
            "grade": ["A", "A", "A"],
            "origination_date": ["2014-01-01T00:00"] * 3,
            "listing_title": ["x"] * 3,
            "principal_paid": [10000.0, 2900.0, 10000.0],
            "interest_paid": [1957.0, 780.0, 300.0],
            "late_fees_paid": [0.0] * 3,
            "debt_sale_proceeds_received": [0.0, 700.0, 0.0],
            "last_payment_date": ["2017-01-01T00:00", "2014-11-01T00:00", "2014-06-01T00:00"],
            "loan_status_description": ["COMPLETED", "CHARGEOFF", "COMPLETED"],
        }
    )
    return d


def test_amortising_balance_reaches_zero_at_term():
    b = book.scheduled_balance([10000.0], [0.12], [332.14], [0, 12, 36])
    assert np.isclose(b[0], 10000) and 6000 < b[1] < 7500 and abs(b[2]) < 5


def test_snapshot_drops_repaid_and_written_off_and_stages_the_rest(tmp_path):
    p = tmp_path / "l.csv.gz"
    _loans().to_csv(p, index=False)
    d = book.load(p)
    assert list(d.default_mob.fillna(0)) == [0, 11, 0]
    s = book.snapshot(d, "2015-01-15")  # loan 2: last paid Nov 2014, two payments missed -> stage 2; loan 3 repaid
    assert list(s.loan_number) == [1, 2]
    assert list(s.stage) == [1, 2]
    assert np.isclose(s.loc[1, "balance"], 10000 - 2900)
    assert list(book.snapshot(d, "2015-06-15").loan_number) == [1]  # loan 2 written off after 5 missed payments


def test_hazard_counts_each_default_once():
    d = pd.DataFrame({"grade": ["A"] * 4, "exit_mob": [36, 10, 36, 5], "default_mob": [np.nan, 10, np.nan, np.nan]})
    h = vintage.hazards(d)["A"]
    assert np.isclose(h.loc[10], 1 / 3) and h.drop(10).sum() == 0


def test_stage_one_uses_twelve_months_and_later_stages_lifetime():
    hz = pd.DataFrame({"A": np.full(36, 0.01)}, index=range(1, 37))
    p = ecl.Parameters(hz, {2: 0.5, 3: 0.9}, pd.Series({"A": 0.8}))
    snap = pd.DataFrame(
        {
            "grade": ["A"] * 3,
            "mob": [6, 6, 6],
            "amount_borrowed": [10000.0] * 3,
            "borrower_rate": [0.12] * 3,
            "installment": [332.14] * 3,
            "stage": [1, 2, 3],
            "balance": [8500.0] * 3,
        }
    )
    e = ecl.allowance(snap, p)
    assert np.isclose(e.pd_12m[0], 1 - 0.99**12)
    assert e.ecl[0] < e.ecl_lifetime[0]
    assert np.isclose(e.ecl[1], 0.5 * 8500 * 0.8) and np.isclose(e.ecl[2], 0.9 * 8500 * 0.8)


def test_roll_rate_rows_sum_to_one_and_write_off_is_absorbing():
    cards = pd.DataFrame({c: [0, 2, 3, 6] for c in rollrate.PAY_MONTHS} | {c: [100] * 4 for c in rollrate.BILL_MONTHS})
    t = rollrate.matrix(cards)
    assert np.allclose(t.sum(axis=1), 1)
    assert rollrate.write_off_probability(t).iloc[3] == 1


def test_appetite_status_respects_direction():
    assert appetite.status(0.07, 0.055, 0.065, True).startswith("Red")
    assert appetite.status(0.06, 0.055, 0.065, True).startswith("Amber")
    assert appetite.status(0.045, 0.05, 0.04, False).startswith("Amber")
    assert appetite.status(0.06, 0.05, 0.04, False).startswith("Green")


def test_published_metrics():
    m = json.loads((config.REPORTS / "metrics.json").read_text())
    v = m["vintage"]["cum_default_final"]
    assert v["2014"] > v["2013"]
    st = m["ecl"]["stages"]
    assert st["1"]["coverage"] < st["2"]["coverage"]
    assert abs(sum(s["share_of_balance"] for s in st.values()) - 1) < 1e-6
    bt = m["ecl"]["backtest_in_sample"]
    assert abs(bt["ecl_allowance"] / bt["realised_loss_12m_stage1_plus_delinquent"] - 1) < 0.1
    bt = m["ecl"]["backtest_out_of_sample"]
    assert bt["ecl_allowance"] == m["ecl"]["scenarios"]["weighted"]  # the backtest uses the booked, weighted ECL
    eclv = [s["ecl"] for s in m["stress"].values()]
    assert eclv[0] == min(eclv)
    assert (config.REPORTS / "risk_committee_report.md").read_text().startswith("# Consumer Loan Book")
