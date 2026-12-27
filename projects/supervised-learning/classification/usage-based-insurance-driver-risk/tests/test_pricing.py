"""Pricing study: metrics, models, tariff card and Indonesia business case on synthetic policies."""
import numpy as np
import pandas as pd
import pytest

from src import metrics as M, models as MD, pricing_id as P, settings as S, tariff as T


def test_gini_perfect_and_random():
    y = np.array([0, 0, 0, 1, 2]); e = np.ones(5)
    assert M.gini(y, e, y) == pytest.approx(1.0)
    assert abs(M.gini(np.r_[y, y], np.ones(10), np.zeros(10))) < 0.6


def test_poisson_deviance_zero_for_exact():
    assert M.poisson_deviance([1, 2], [1, 1], [1, 2]) == pytest.approx(0.0, abs=1e-9)


def test_decile_table_sums(portfolio):
    t = M.decile_table(portfolio.nb_claim, portfolio.exposure, np.full(len(portfolio), 0.05))
    assert t["observed"].sum() == portfolio.nb_claim.sum() and len(t) == 10


def test_glm_recovers_braking_effect(portfolio):
    res = MD.fit_poisson_glm(portfolio, S.GLM_TELEMATICS)
    assert res.params["log_brake_08miles"] == pytest.approx(0.5, abs=0.25)
    assert (MD.relativities(res)["relativity"] > 0).all()


def test_tariff_card_matches_glm(portfolio, tmp_path):
    res = MD.fit_poisson_glm(portfolio, S.GLM_TELEMATICS)
    card = T.export_card(res, MD.glm_rate(res, portfolio), path=tmp_path / "card.json")
    row = portfolio.iloc[7].to_dict()
    assert T.rate(card, row) == pytest.approx(MD.glm_rate(res, portfolio.iloc[[7]])[0], rel=1e-6)
    assert 0 <= T.percentile(card, T.rate(card, row)) <= 1


def test_gbm_balance_property(portfolio):
    tr, va = portfolio.iloc[:2200].reset_index(drop=True), portfolio.iloc[2200:].reset_index(drop=True)
    m = MD.PoissonGBM(["brake_08miles", "total_miles_driven", "region"],
                      params=dict(n_estimators=200, min_child_samples=50)).fit(tr, va)
    pred = (m.predict(va) * va.exposure).sum()
    assert pred == pytest.approx(va.nb_claim.sum(), rel=1e-6)


def test_band_rate_stays_inside_ojk_band():
    r = P.band_rate(P.risk_percentile(np.random.default_rng(1).gamma(1, 1, 500)))
    assert r.min() >= S.OJK_BAND[0] and r.max() <= S.OJK_BAND[1]


def test_flat_tariff_hits_market_claims_ratio(portfolio):
    t = P.cross_subsidy(portfolio.brake_08miles + 1, portfolio.amt_claim, portfolio.exposure)
    assert t["claims"].sum() / t["premium"].sum() == pytest.approx(S.MARKET_CLAIMS_RATIO)


def test_adverse_selection_hurts_incumbent(portfolio):
    pp = np.exp(0.5 * np.log1p(portfolio.brake_08miles) + 0.3 * np.log1p(portfolio.total_miles_driven))
    a = P.adverse_selection(pp, portfolio.amt_claim, portfolio.exposure, switch_rates=(0.5,))
    assert a.loc[0, "incumbent_lr_after"] > a.loc[0, "incumbent_lr_before"]


def test_glm_lite_matches_full_glm(portfolio):
    import pickle
    res = MD.fit_poisson_glm(portfolio, S.GLM_TELEMATICS)
    lite = pickle.loads(pickle.dumps(MD.GLMLite(res)))
    np.testing.assert_allclose(MD.glm_rate(lite, portfolio.iloc[:200]), MD.glm_rate(res, portfolio.iloc[:200]), rtol=1e-9)


def test_champion_tariff_has_no_gender_or_credit(portfolio):
    res = MD.fit_poisson_glm(portfolio, S.GLM_TARIFF)
    assert not any("insured_sex" in t or "credit_score" in t for t in res.params.index)


def test_relative_contributions_are_one_for_reference(portfolio, tmp_path):
    res = MD.fit_poisson_glm(portfolio, S.GLM_TARIFF)
    ref = T.reference_policy(portfolio)
    card = T.export_card(res, MD.glm_rate(res, portfolio), path=tmp_path / "c.json", extra={"reference_policy": ref})
    assert all(v == pytest.approx(1.0) for v in T.relative_contributions(card, ref).values())
