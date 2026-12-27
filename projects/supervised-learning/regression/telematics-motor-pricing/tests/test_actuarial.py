"""Tariff implementation: rating factor table, one-way A/E, off-balance and dislocation."""

import numpy as np
import pytest

from src import actuarial as act
from src import models as mdl
from src import settings as cfg


def test_off_balance_restores_total_premium():
    old, new = np.array([100.0, 200, 300]), np.array([50.0, 250, 500])
    assert (new * act.off_balance(old, new)).sum() == pytest.approx(old.sum())


def test_dislocation_cap_and_neutrality():
    rng = np.random.default_rng(0)
    old = rng.gamma(2, 100, 5000)
    new = old * rng.lognormal(0, 0.5, 5000)
    d = act.dislocation(old, new, cap=0.25)
    assert d["table"]["uncapped"].sum() == pytest.approx(1.0) and d["table"][
        "capped"
    ].sum() == pytest.approx(1.0)
    assert (old * (1 + d["change_capped"])).sum() == pytest.approx(old.sum())
    assert np.abs(d["change_capped"]).max() < np.abs(d["change"]).max()


def test_one_way_totals(portfolio):
    df = portfolio.assign(expected=0.05 * portfolio.exposure)
    t = act.one_way(df, "region", "nb_claim", "expected")
    assert (
        t.observed.sum() == portfolio.nb_claim.sum()
        and t.exposure_share.sum() == pytest.approx(1.0)
    )


def test_rating_table_has_base_levels_and_bands(portfolio):
    res = mdl.fit_poisson_glm(portfolio, cfg.GLM_TARIFF)
    t = act.rating_factor_table(res, portfolio)
    assert (t.level.str.contains("base")).any()
    brakes = t[t.factor == "harsh brakes per 1,000 km"].relativity.to_numpy()
    assert np.all(np.diff(brakes) > 0)  # positive coefficient: more braking, higher relativity
