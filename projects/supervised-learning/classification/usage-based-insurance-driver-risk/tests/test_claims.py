"""Claims-pricing study (Part 2): metrics, models, tariff card and Indonesia business case on synthetic policies."""
import numpy as np
import pandas as pd
import pytest

from src.claims import metrics as M, models as MD, pricing_id as P, settings as S, tariff as T


@pytest.fixture(scope="module")
def portfolio():
    """3,000 synthetic policies whose claim rate rises with harsh braking and mileage."""
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({
        "insured_sex": rng.choice(["Male", "Female"], n), "marital": rng.choice(["Married", "Single"], n),
        "car_use": rng.choice(["Commute", "Private", "Commercial"], n), "region": rng.choice(["Urban", "Rural"], n),
        "territory": rng.choice(["11", "22", "33"], n).astype(str),
        "insured_age": rng.integers(18, 80, n), "car_age": rng.integers(0, 15, n),
        "credit_score": rng.integers(500, 900, n), "annual_miles_drive": rng.uniform(3000, 20000, n),
        "years_noclaims": rng.integers(0, 50, n), "total_miles_driven": rng.uniform(100, 15000, n),
        "annual_pct_driven": rng.uniform(0.1, 1, n), "pct_drive_rush_am": rng.uniform(0, 0.3, n),
        "pct_drive_rush_pm": rng.uniform(0, 0.3, n), "pct_drive_wkend": rng.uniform(0.1, 0.4, n),
        "brake_08miles": rng.poisson(6, n), "accel_08miles": rng.poisson(3, n),
        "exposure": rng.uniform(0.3, 1.0, n)})
    lam = np.exp(-4 + 0.5 * np.log1p(df.brake_08miles) + 0.3 * np.log1p(df.total_miles_driven) - 2)
    df["nb_claim"] = rng.poisson(lam * df.exposure)
    df["amt_claim"] = df.nb_claim * rng.gamma(2, 1500, n)
    df["severity"] = np.where(df.nb_claim > 0, df.amt_claim / df.nb_claim.clip(lower=1), np.nan)
    return df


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
