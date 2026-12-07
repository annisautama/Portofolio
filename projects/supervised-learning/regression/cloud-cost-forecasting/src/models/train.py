"""Model comparison with a rolling-origin backtest, final fit, and MLflow tracking.

Run:  python -m src.models.train
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src import config
from src.data.validate import load_clean
from src.features.build_features import CATEGORICAL, FEATURES, LEVEL_FEATURES, build_features
from src.models import intervals
from src.models.evaluate import evaluate_frame

RS = config.RANDOM_STATE
FINAL_MODEL = "LightGBM"
# Chosen in the backtest (notebook 05): robust L1 loss on the scale-free target for short horizons,
# squared loss on the dollar target for 30 days, where the ratio target kept extrapolating 2022 growth.
HORIZON_CONFIG = {1: {"target": "ratio", "objective": "l1"},
                  7: {"target": "ratio", "objective": "l1"},
                  30: {"target": "raw", "objective": "l2"}}
# Production choice per horizon after the final evaluation (notebook 06): the 28-day run-rate stays the
# champion for 30-day budgets and the ML model runs as a monitored challenger.
PRODUCTION_METHOD = {1: "ml", 7: "ml", 30: "run_rate"}
SEARCH_SPACE = {
    "n_estimators": [300, 500, 800],
    "learning_rate": [0.02, 0.03, 0.05],
    "num_leaves": [15, 31, 63],
    "min_child_samples": [10, 20, 40],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0],
}


# --------------------------------------------------------------------------- baselines
def add_baselines(t: pd.DataFrame) -> pd.DataFrame:
    """Classical forecasts every team should beat. All use information up to the origin day only."""
    h = int(t["horizon"].iloc[0])
    t = t.copy()
    t["pred_naive"] = h * t["lag_1"]
    t["pred_moving_average_7"] = h * t["rolling_mean_7"]
    # Weekly seasonal naive: repeat last week's pattern (for h = 1: the same weekday last week).
    t["pred_seasonal_naive"] = t["lag_7"] if h == 1 else h * t["rolling_mean_7"] if h == 7 else h * t["rolling_mean_28"]
    t["pred_run_rate_28"] = h * t["rolling_mean_28"]
    return t


# --------------------------------------------------------------------------- models
def _preprocessor(features: list[str], scale: bool) -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else []))
    return ColumnTransformer([("num", num, features),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])


def candidate_models() -> dict:
    return {
        "Ridge": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5,
                                               n_jobs=4, random_state=RS),
        "XGBoost": XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=5, subsample=0.8,
                                colsample_bytree=0.8, min_child_weight=5, n_jobs=4, random_state=RS),
        "LightGBM": LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=4,
                                  random_state=RS, verbose=-1),
    }


def make_pipeline(model, target: str = "ratio") -> Pipeline:
    feats = FEATURES if target == "ratio" else FEATURES + LEVEL_FEATURES
    return Pipeline([("prep", _preprocessor(feats, scale=isinstance(model, Ridge))), ("model", model)])


def predict_cost(pipe: Pipeline, X: pd.DataFrame, target: str = "ratio") -> np.ndarray:
    p = pipe.predict(X)
    if target == "ratio":
        return p * X["horizon"].to_numpy() * X["rolling_mean_7"].to_numpy()
    return p


def fit(pipe: Pipeline, X: pd.DataFrame, target: str = "ratio") -> Pipeline:
    pipe = clone(pipe)
    return pipe.fit(X, X["target_ratio"] if target == "ratio" else X["target"])


# --------------------------------------------------------------------------- backtest
def split_train_test(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train: target window ends on or before TRAIN_END. Test: origin on/after TRAIN_END, window inside test."""
    h = int(t["horizon"].iloc[0])
    t = t.dropna(subset=["target"])
    end = t[config.DATE] + pd.Timedelta(days=h)
    train = t[end <= pd.Timestamp(config.TRAIN_END)]
    test = t[t[config.DATE] >= pd.Timestamp(config.TRAIN_END)]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def backtest_folds(train: pd.DataFrame, start: str = config.BACKTEST_START):
    """Expanding window, one fold per month. Training rows must have their whole target window observed
    before the fold's first origin (purge gap = horizon), otherwise the model sees the future."""
    h = int(train["horizon"].iloc[0])
    months = pd.date_range(start, config.TRAIN_END, freq="MS")
    for m in months:
        val = train[(train[config.DATE] >= m) & (train[config.DATE] < m + pd.offsets.MonthBegin(1))]
        fit_rows = train[train[config.DATE] + pd.Timedelta(days=h) <= m]
        if len(val):
            yield m, fit_rows, val


def backtest(train: pd.DataFrame, pipe: Pipeline, target: str = "ratio") -> pd.DataFrame:
    """Out-of-fold predictions for every validation month."""
    parts = []
    for m, fit_rows, val in backtest_folds(train):
        model = fit(pipe, fit_rows, target)
        v = val.copy()
        v["pred"] = predict_cost(model, v, target)
        v["fold"] = m
        parts.append(v)
    return pd.concat(parts, ignore_index=True)


def compare(tables: dict[int, pd.DataFrame], models: dict | None = None, log=None) -> pd.DataFrame:
    """Backtest every baseline and model for every horizon."""
    models = models or candidate_models()
    rows = []
    for h, t in tables.items():
        train, _ = split_train_test(add_baselines(t))
        val_all = train[train[config.DATE] >= pd.Timestamp(config.BACKTEST_START)]
        for b in ["pred_naive", "pred_seasonal_naive", "pred_moving_average_7"]:
            rows.append({"horizon": h, "model": b.replace("pred_", "").replace("_", " ").title(), "kind": "baseline",
                         **evaluate_frame(val_all, b)})
        for name, est in models.items():
            for target in (["ratio", "raw"] if name in ("XGBoost", "LightGBM") else ["ratio"]):
                t0 = time.time()
                oof = backtest(train, make_pipeline(est, target), target)
                res = {"horizon": h, "model": name + (" (raw $ target)" if target == "raw" else ""),
                       "kind": "ml", **evaluate_frame(oof, "pred"), "fit_seconds": time.time() - t0}
                rows.append(res)
                if log:
                    log(res)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- tuning
def final_estimator(h: int, params: dict | None = None):
    est = candidate_models()[FINAL_MODEL].set_params(objective=HORIZON_CONFIG[h]["objective"])
    return est.set_params(**(params or {}))


def tune(tables: dict[int, pd.DataFrame], n_iter: int = 12, seed: int = RS) -> tuple[dict, pd.DataFrame]:
    """Random search per horizon, scored by company-level WAPE in the rolling-origin backtest."""
    rng = np.random.default_rng(seed)
    rows, best = [], {}
    for h, t in tables.items():
        train, _ = split_train_test(add_baselines(t))
        target = HORIZON_CONFIG[h]["target"]
        candidates = [{}] + [{k: v[rng.integers(len(v))] for k, v in SEARCH_SPACE.items()} for _ in range(n_iter)]
        for i, params in enumerate(candidates):
            oof = backtest(train, make_pipeline(final_estimator(h, params), target), target)
            m = evaluate_frame(oof, "pred")
            rows.append({"horizon": h, "candidate": i, "params": params or "default",
                         "workload_WAPE": m["workload_WAPE"], "total_WAPE": m["total_WAPE"], "total_Bias": m["total_Bias"]})
        res = pd.DataFrame([r for r in rows if r["horizon"] == h])
        winner = res.loc[res["total_WAPE"].idxmin()]
        best[h] = {} if winner["params"] == "default" else winner["params"]
    return best, pd.DataFrame(rows)


# --------------------------------------------------------------------------- final fit
def fit_final(tables: dict[int, pd.DataFrame], params: dict | None = None) -> dict:
    """Fit one model per horizon on all training data, with conformal intervals from backtest residuals."""
    artifact = {"horizons": {}, "features": FEATURES, "categorical": CATEGORICAL,
                "metadata": {"model": FINAL_MODEL, "train_end": config.TRAIN_END,
                             "interval_level": config.INTERVAL_LEVEL, "horizon_config": HORIZON_CONFIG,
                             "params": params or {}}}
    for h, t in tables.items():
        train, _ = split_train_test(add_baselines(t))
        target = HORIZON_CONFIG[h]["target"]
        pipe = make_pipeline(final_estimator(h, (params or {}).get(h)), target)
        oof = backtest(train, pipe, target)
        rr = oof.assign(pred=oof["pred_run_rate_28"])
        artifact["horizons"][h] = {
            "model": fit(pipe, train, target),
            "target": target,
            "production_method": PRODUCTION_METHOD[h],
            "conformal": intervals.fit_conformal(oof, by_workload=True),
            "conformal_total": intervals.fit_conformal(oof, total=True),
            "conformal_run_rate": intervals.fit_conformal(rr, by_workload=True),
            "conformal_run_rate_total": intervals.fit_conformal(rr, total=True),
            "backtest": oof[[config.DATE, config.SERIES, "target", "pred", "pred_seasonal_naive", "pred_run_rate_28"]],
        }
    return artifact


def forecast_frame(artifact: dict, h: int, X: pd.DataFrame) -> pd.DataFrame:
    """Point forecast plus per-workload conformal interval for feature rows X."""
    hz = artifact["horizons"][h]
    out = X[[config.DATE, config.SERIES]].copy()
    out["forecast"] = predict_cost(hz["model"], X, hz["target"])
    out["lower"], out["upper"] = intervals.apply_conformal(out["forecast"], X[config.SERIES], hz["conformal"])
    return out


def test_metrics(artifact: dict, tables: dict[int, pd.DataFrame]) -> dict:
    """Final, one-time evaluation on the untouched test period (company-level WAPE per horizon)."""
    out = {}
    for h, t in tables.items():
        _, test = split_train_test(add_baselines(t))
        test = test.assign(pred=forecast_frame(artifact, h, test)["forecast"].to_numpy())
        m = evaluate_frame(test, "pred")
        out[f"test_total_WAPE_h{h}"] = m["total_WAPE"]
        out[f"test_workload_WAPE_h{h}"] = m["workload_WAPE"]
    return out


def main() -> None:
    from src import tracking
    from src.models import anomaly

    df = load_clean()
    tables = build_features(df)
    results = compare(tables, log=tracking.log_backtest)
    print(results[["horizon", "model", "workload_WAPE", "total_WAPE", "total_MASE"]].round(3).to_string())
    params, _ = tune(tables)
    artifact = fit_final(tables, params)
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(artifact, config.FORECASTER_PATH)
    metrics = test_metrics(artifact, tables)
    print({k: round(v, 2) for k, v in metrics.items()})
    print("registered version:", tracking.register_final(artifact, metrics))

    events = pd.read_csv(config.RAW_PATH.parent / "anomaly_events.csv", parse_dates=["start", "end"])
    scores = anomaly.walk_forward_scores(df, tables[1])
    _, thresholds = anomaly.choose_thresholds(scores, events)
    _, combined = anomaly.choose_combined(scores, events)
    joblib.dump(anomaly.fit_detector(df, scores, thresholds, combined), config.ANOMALY_PATH)
    print("saved", config.FORECASTER_PATH, config.ANOMALY_PATH)


if __name__ == "__main__":
    main()
