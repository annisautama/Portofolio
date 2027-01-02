import json

import numpy as np
import pandas as pd

from src.credit import config, exposure, features, loans, scorecard, woe


def _toy(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.integers(0, 5, size=n).astype(float)
    p = 1 / (1 + np.exp(-(-1.5 + 0.9 * x1 + 0.4 * x2)))
    return pd.DataFrame({"x1": x1, "x2": x2}), (rng.random(n) < p).astype(int)


def test_woe_bins_are_monotonic_and_informative():
    X, y = _toy()
    b = woe.fit(X.x1, y)
    assert np.all(np.diff(b.bad_rate) >= 0) or np.all(np.diff(b.bad_rate) <= 0)
    assert b.iv > 0.1
    assert (b.count / len(y) >= 0.05).all()


def test_woe_transform_uses_the_right_bin():
    b = woe.Binning(
        edges=np.array([0.0, 1.0]), woe=np.array([1.0, 2.0, 3.0]), iv=0.0, bad_rate=np.zeros(3), count=np.ones(3)
    )
    assert list(b.transform([-5, 0.0, 0.5, 1.0, 7])) == [1.0, 1.0, 2.0, 2.0, 3.0]


def test_scorecard_points_add_up_to_the_score():
    X, y = _toy()
    sc = scorecard.fit_scorecard(X, y)
    pts = sc.points_table()
    row = X.iloc[[7]]
    total = 0.0
    for f in sc.features:
        t = pts[pts.feature == f]
        v = row[f].iloc[0]
        total += t[(v > t["from"]) & (v <= t["to"])].points.iloc[0]
    assert abs(total - sc.score(row)[0]) <= len(sc.features)  # rounding: at most half a point per feature


def test_ccf_is_clipped_and_needs_undrawn_limit():
    ccf = exposure.realised_ccf(limit=[100, 100, 100], balance_before=[20, 20, 99], balance_near_default=[60, 150, 100])
    assert np.isclose(ccf[0], 0.5) and ccf[1] == 1.0 and np.isnan(ccf[2])


def test_ead_adds_the_drawn_share_of_the_undrawn_limit():
    table = pd.DataFrame({"ccf": [0.1, 0.2, 0.3, 0.4, 0.5]})
    ead = exposure.ead(table, limit=[100.0], balance=[40.0])  # utilisation 40 % -> second band
    assert np.isclose(ead[0], 40 + 0.2 * 60)


def test_portfolio_ratios():
    d = pd.DataFrame(
        {
            "grade": ["A", "B"],
            "anr_years": [100.0, 100.0],
            "revenue": [10.0, 20.0],
            "ead": [0.0, 30.0],
            "recovery": [0.0, 6.0],
            "default": [0, 1],
        }
    )
    s = loans.summarise(d, cost_of_funds=0.04, opex=0.03)
    assert np.isclose(s["wo_anr"], 30 / 200) and np.isclose(s["coc"], 24 / 200)
    assert np.isclose(s["roa"], (30 - 24 - 0.07 * 200) / 200)
    s_up = loans.summarise(d, cost_of_funds=0.04, opex=0.03, price_uplift={"B": 0.05})
    assert np.isclose(s_up["profit"] - s["profit"], 0.05 * 100)


def test_thin_grade_takes_the_decision_of_the_grade_above():
    counts = pd.Series({"A": 1000, "B": 1000, "C": 10})
    out = loans._thin_grades_follow({"A": False, "B": True, "C": False}, counts, min_loans=200)
    assert out == {"A": False, "B": True, "C": True}


def test_model_does_not_use_excluded_characteristics():
    assert not set(features.FEATURES) & {c.lower() for c in config.EXCLUDED}
    assert not set(features.FEATURES) & set(config.EXCLUDED)


def test_published_metrics_are_consistent():
    m = json.loads((config.REPORTS / "metrics.json").read_text())
    a, b = m["pd_ead"], m["lgd_pricing_profit"]
    assert 0.3 < a["scorecard"]["gini_test"] < a["scorecard"]["gini_train"] + 0.05
    assert a["ccf"]["ead_to_balance_test"] > 1
    for yr in ("2013", "2014"):
        c = b["components"][yr]
        pds = [c[g]["pd"] for g in "ABCDEF"]
        assert pds == sorted(pds)  # PD rises from grade A to F
        assert 0.5 < b["lgd_pooled"][yr] < 1
    r = b["policy"]["results"]
    assert r["cutoff"]["2013"]["roa"] >= r["approve_all"]["2013"]["roa"]  # chosen on 2013, so at least as good there
    rec = b["policy"]["recommended"]
    assert all(v == "green" for v in r[rec]["2013"]["appetite"].values())  # planned inside the triggers
    assert all(v != "red" for v in r[rec]["2014"]["appetite"].values())  # and still inside the limits out of time


def test_evidence_tools():
    from src.credit import evidence as E

    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(x - 1)))).astype(float)
    b = woe.fit(x, y)
    t = E.woe_table(b, x, y)
    assert np.allclose(t.woe, b.woe) and (t.se > 0).all()
    r = E.iv_noise(b, x, y, n_perm=50)
    assert r["iv"] > r["iv_noise_p95"] and r["p_value"] < 0.05
    noise = E.iv_noise(b, x, rng.permutation(y), n_perm=50)
    assert noise["iv"] < 10 * noise["iv_noise_expected"]  # IV of pure noise sits near its floor, above zero
    X = pd.DataFrame({"a": x, "b": x + rng.normal(scale=0.3, size=4000)})
    st = E.fit_stumps(X, y, n=60)
    steps = E.stump_steps(st, list(X.columns))
    assert np.allclose(E.stump_logit(st, steps, X), st.decision_function(X))
    g = E.gini_inside_cutoff(y, 1 / (1 + np.exp(-x)))
    assert g.gini.iloc[0] > g.gini.iloc[-1]
