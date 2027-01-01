"""Loan-level timeline of the Lending Club 36-month loans: when each loan defaulted, what it owed, what it lost."""

import numpy as np
import pandas as pd

from . import config


def months_between(start: pd.Series, end: pd.Series) -> pd.Series:
    return (end.dt.year - start.dt.year) * 12 + (end.dt.month - start.dt.month)


def scheduled_balance(amount, rate, installment, mob):
    """Principal still owed after `mob` scheduled instalments of an amortising loan."""
    r = np.asarray(rate, float) / 12
    m = np.clip(np.asarray(mob, float), 0, config.TERM)
    g = (1 + r) ** m
    return np.clip(np.asarray(amount, float) * g - np.asarray(installment, float) * (g - 1) / r, 0, None)


def load(path=config.LOANS) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d[d.loan_status_description.isin(["COMPLETED", "CHARGEOFF"])].copy()
    d["origination"] = pd.to_datetime(d.origination_date)
    d["vintage"] = d.origination.dt.to_period("M")
    d["year"] = d.origination.dt.year
    d["default"] = (d.loan_status_description == "CHARGEOFF").astype(int)
    last = pd.to_datetime(d.last_payment_date)
    # months on book of the last payment; a loan that never paid has 0
    d["last_pay_mob"] = months_between(d.origination, last).fillna(0).clip(lower=0).astype(int)
    # default event = the first missed payment, the month after the last one
    d["default_mob"] = np.where(d["default"] == 1, d.last_pay_mob + 1, np.nan)
    d["exit_mob"] = np.where(d["default"] == 1, d.default_mob, d.last_pay_mob).astype(int)
    d["ead"] = np.where(d["default"] == 1, d.amount_borrowed - d.principal_paid, 0.0)
    d["recovery"] = np.where(d["default"] == 1, d.debt_sale_proceeds_received, 0.0)
    d["net_loss"] = d.ead - d.recovery
    d["anr_years"] = d.interest_paid / d.borrower_rate
    return d.reset_index(drop=True)


def lgd_by_grade(d: pd.DataFrame) -> pd.Series:
    b = d[d["default"] == 1].groupby("grade")
    return 1 - b.recovery.sum() / b.ead.sum()


def snapshot(d: pd.DataFrame, date: str) -> pd.DataFrame:
    """The book on a reporting date: loans issued and not yet repaid or charged off, with what was known then."""
    date = pd.Timestamp(date)
    s = d[d.origination < date].copy()
    s["mob"] = months_between(s.origination, pd.Series(date, index=s.index))
    # payments missed by the reporting date (only loans that later defaulted can have missed any)
    s["missed"] = np.where(s["default"] == 1, (s.mob - s.last_pay_mob).clip(lower=0), 0)
    repaid = (s["default"] == 0) & (s.last_pay_mob < s.mob)
    written_off = (s["default"] == 1) & (s.missed >= config.CHARGE_OFF_LAG_MONTHS)
    s = s[~repaid & ~written_off & (s.mob < config.TERM + config.CHARGE_OFF_LAG_MONTHS)].copy()
    sched = scheduled_balance(s.amount_borrowed, s.borrower_rate, s.installment, s.mob)
    owed_at_default = (s.amount_borrowed - s.principal_paid).to_numpy()
    s["balance"] = np.where(s.missed > 0, owed_at_default, sched)
    s["stage"] = np.select([s.missed >= config.STAGE3_MISSED, s.missed >= config.STAGE2_MISSED], [3, 2], 1)
    return s.reset_index(drop=True)
