"""Regional benchmarks: level mappings, GLM recovery of a known effect, bootstrap interval."""

import numpy as np
import pandas as pd

from src import regional as reg


def test_every_swedish_area_and_ev_class_is_mapped():
    assert set(reg.AREA.values()) == {
        "1 big-city centre",
        "2 suburbs, middle-sized cities",
        "3 lesser towns",
        "4 small towns, countryside",
        "5 north and Gotland",
    }
    assert len(set(reg.EV.values())) == 6 and all(v[0].isdigit() for v in reg.EV.values())


def test_glm_recovers_an_area_effect():
    rng = np.random.default_rng(2)
    n = 20000
    df = pd.DataFrame(
        {"area": rng.choice(["city", "rural"], n), "exposure": rng.uniform(0.2, 1, n)}
    )
    lam = 0.02 * np.where(df.area == "city", 4.0, 1.0)
    df["claims"] = rng.poisson(lam * df.exposure)
    res = reg.fit_glm(df, {"area": "rural"})
    rel = [r for r in reg.relativity_table(res, {"area": "rural"}) if r["level"] == "city"][0]
    assert rel["low"] < 4.0 < rel["high"]


def test_gini_interval_contains_estimate():
    rng = np.random.default_rng(3)
    e = rng.uniform(0.5, 1, 4000)
    rate = np.exp(rng.normal(-3, 0.6, 4000))
    y = rng.poisson(rate * e)
    ci = reg.gini_ci(y, e, rate, n=100)
    assert ci["ci_low"] < ci["gini"] < ci["ci_high"] and ci["gini"] > 0
