"""Leakage checks: removing crash events and the upfront-information formula."""

import pandas as pd
import pytest

from src import leakage as lk
from src import settings as cfg


def _policies():
    df = pd.DataFrame({"nb_claim": [0, 1, 2], "total_miles_driven": [1000.0, 1000.0, 2000.0]})
    for c in cfg.HARSH:
        df[c] = 5.0
    return df


def test_remove_crash_events_subtracts_one_brake_per_claim_as_a_rate():
    out = lk.remove_crash_events(_policies(), events_per_claim=1)
    assert out["brake_08miles"].tolist() == pytest.approx([5.0, 4.0, 4.0])
    assert out["accel_08miles"].tolist() == [5.0, 5.0, 5.0]  # acceleration is untouched


def test_remove_crash_events_never_goes_below_zero():
    out = lk.remove_crash_events(_policies(), events_per_claim=10)
    assert (out[lk.BRAKES] >= 0).all().all()


def test_prior_information_formula_uses_only_what_is_known_upfront():
    assert "log_total_miles_driven" not in lk.PRIOR_INFORMATION
    assert "annual_pct_driven" not in lk.PRIOR_INFORMATION
    assert "log_annual_miles_drive" in lk.PRIOR_INFORMATION  # declared at inception
    assert "insured_sex" not in lk.CLASSICAL and "credit_score" not in lk.CLASSICAL
