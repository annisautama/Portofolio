"""Frequency and severity models: Poisson and gamma GLMs (champion), LightGBM with exposure offset
(challenger)."""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from src import settings as cfg
from src.features import add_glm_columns, lgbm_frame


# --------------------------------------------------------------------------------------------- GLM
def fit_poisson_glm(train: pd.DataFrame, rhs: str):
    """Poisson GLM, log link, log(exposure) offset: the actuarial standard for claim frequency."""
    data = add_glm_columns(train)
    res = smf.glm(
        f"nb_claim ~ {rhs}", data, family=sm.families.Poisson(), offset=data["log_exposure"]
    ).fit()
    return res


class GLMLite:
    """A fitted GLM reduced to its coefficients (a few KB instead of ~100 MB, and no patsy objects
    to pickle).

    Terms follow the formulas in settings.py: 'Intercept', 'C(var)[T.level]', 'age_band[T.level]',
    numeric columns.
    """

    def __init__(self, res):
        self.params = res.params.copy()

    def design(self, df: pd.DataFrame) -> pd.DataFrame:
        data = add_glm_columns(df)
        cols = {}
        for term in self.params.index:
            if term == "Intercept":
                cols[term] = np.ones(len(data))
            elif "[T." in term:
                var, level = term.split("[T.")
                var = var[2:-1] if var.startswith("C(") else var
                cols[term] = (data[var].astype(str) == level[:-1]).to_numpy(float)
            else:
                cols[term] = data[term].to_numpy(float)
        return pd.DataFrame(cols, index=data.index)

    def predict_linear(self, df: pd.DataFrame) -> np.ndarray:
        return self.design(df).to_numpy() @ self.params.to_numpy()


def glm_rate(res, df: pd.DataFrame) -> np.ndarray:
    """Predicted claims per policy-year (offset = 0), or mean severity for a gamma GLM."""
    if isinstance(res, GLMLite):
        return np.exp(res.predict_linear(df))
    data = add_glm_columns(df)
    return np.asarray(res.predict(data, offset=np.zeros(len(data))))


def lr_test(full, reduced) -> dict:
    from scipy.stats import chi2

    stat = 2 * (full.llf - reduced.llf)
    dof = full.df_model - reduced.df_model
    return {"lr_stat": float(stat), "df": int(dof), "p_value": float(chi2.sf(stat, dof))}


def relativities(res) -> pd.DataFrame:
    """exp(coefficient) with 95 % CI: the multiplicative tariff factors."""
    ci = res.conf_int()
    t = pd.DataFrame(
        {
            "coef": res.params,
            "relativity": np.exp(res.params),
            "ci_low": np.exp(ci[0]),
            "ci_high": np.exp(ci[1]),
            "p_value": res.pvalues,
        }
    )
    return t.drop(index="Intercept")


# ---------------------------------------------------------------------------------------- LightGBM
class PoissonGBM:
    """LightGBM Poisson model with log(exposure) offset, optional base score (boosting a GLM),
    early stopping."""

    def __init__(self, features, objective="poisson", params=None):
        self.features, self.objective = list(features), objective
        self.params = {**cfg.LGBM_PARAMS, **(params or {})}
        self.model, self.categories, self.intercept, self.balance = None, None, 0.0, 1.0

    def _design(self, df):
        return lgbm_frame(df, self.features, self.categories)

    def fit(self, train, valid, base_train=None, base_valid=None, target="nb_claim", weight=None):
        from src.features import category_levels

        self.categories = category_levels(train)
        off_tr = (
            np.log(train["exposure"].to_numpy()) if target == "nb_claim" else np.zeros(len(train))
        )
        off_va = (
            np.log(valid["exposure"].to_numpy()) if target == "nb_claim" else np.zeros(len(valid))
        )
        if base_train is not None:
            off_tr, off_va = off_tr + np.log(base_train), off_va + np.log(base_valid)
        # Start the trees from the portfolio average, not from exp(0) = 1 (LightGBM skips
        # boost_from_average
        # whenever an init_score is given).
        w_tr = None if weight is None else train[weight].to_numpy()
        w_va = None if weight is None else valid[weight].to_numpy()
        y = train[target].to_numpy()
        self.intercept = float(
            np.log(np.average(y, weights=w_tr) / np.average(np.exp(off_tr), weights=w_tr))
        )
        self.model = lgb.LGBMRegressor(
            objective=self.objective, random_state=cfg.RANDOM_STATE, **self.params
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(
                self._design(train),
                y,
                sample_weight=w_tr,
                init_score=off_tr + self.intercept,
                eval_set=[(self._design(valid), valid[target])],
                eval_sample_weight=[w_va] if w_va is not None else None,
                eval_init_score=[off_va + self.intercept],
                callbacks=[lgb.early_stopping(200, verbose=False)],
            )
        # Balance property (Wüthrich): total predicted = total observed. Estimated on the
        # validation policies, because boosted trees fit the training policies too closely for an
        # in-sample correction to be honest.
        yv = valid[target].to_numpy()
        fitted = np.exp(self._raw(valid) + off_va)
        wv = np.ones(len(yv)) if w_va is None else w_va
        self.balance = float(np.sum(yv * wv) / np.sum(fitted * wv))
        return self

    def _raw(self, df):
        return (
            self.model.predict(self._design(df), raw_score=True, num_iteration=self.best_iteration)
            + self.intercept
        )

    @property
    def best_iteration(self) -> int:
        return int(self.model.best_iteration_)

    def predict(self, df, base=None) -> np.ndarray:
        """Rate per policy-year (frequency) or mean (severity); multiply by `base` when boosting a
        GLM."""
        out = np.exp(self._raw(df)) * self.balance
        return out if base is None else out * np.asarray(base)

    def importance(self) -> pd.Series:
        g = self.model.booster_.feature_importance("gain", iteration=self.best_iteration)
        return pd.Series(g / g.sum(), index=self.features).sort_values(ascending=False)


# ---------------------------------------------------------------------------------------- severity
def fit_gamma_glm(claims: pd.DataFrame, rhs: str):
    data = add_glm_columns(claims)
    return smf.glm(
        f"severity ~ {rhs}",
        data,
        family=sm.families.Gamma(sm.families.links.Log()),
        var_weights=data["nb_claim"],
    ).fit()
