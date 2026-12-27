"""Score decomposition and discrimination-free pricing."""

import numpy as np
import pandas as pd

from src import diagnostics as diag


def test_decomposition_identity_and_constant_model():
    rng = np.random.default_rng(1)
    e = rng.uniform(0.2, 1, 5000)
    lam = np.exp(rng.normal(-2.5, 0.5, 5000))
    y = rng.poisson(lam * e)
    d = diag.score_decomposition(y, e, lam * 1.3)
    assert abs(d["score"] - (d["MCB"] - d["DSC"] + d["UNC"])) < 1e-9
    assert d["MCB"] > 0 and d["DSC"] > 0
    const = diag.score_decomposition(y, e, np.full(5000, y.sum() / e.sum()))
    assert abs(const["DSC"]) < 1e-9 and abs(const["MCB"]) < 1e-9


class _Fake:
    """A 'GLM' whose rate depends on x and on the protected attribute d."""

    def predict(self, data, offset=None):
        return np.exp(-2 + 0.5 * data["x"] + 0.4 * (data["d"] == "b"))


def test_discrimination_free_rate_ignores_the_policyholder_attribute(monkeypatch):
    df = pd.DataFrame({"x": [0.0, 1.0, 0.0, 1.0], "d": ["a", "a", "b", "b"]})
    monkeypatch.setattr(diag.mdl, "glm_rate", lambda res, d: np.asarray(res.predict(d)))
    h = diag.discrimination_free_rate(_Fake(), df, "d", pd.Series({"a": 0.5, "b": 0.5}))
    assert np.allclose(h[[0, 1]], h[[2, 3]])  # same x, different d -> same price
    assert np.allclose(h[0], np.exp(-2) * (0.5 + 0.5 * np.exp(0.4)))
