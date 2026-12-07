"""Leave-one-trip-out experiments, tuning, calibration and the final artifact.

Run from the project root:  python -m src.train
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss, make_scorer
from sklearn.model_selection import RandomizedSearchCV

from src import config
from src.data_loader import load_trips
from src.evaluate import multiclass_metrics, rank_agreement, trip_scores
from src.models import candidate_models, make_pipeline
from src.preprocessing import labeled_xy, leave_one_trip_out

FINAL_FAMILY = "CatBoost"
FINAL_FEATURES = config.RAW_FEATURES
# Log-loss with all four classes declared: a held-out trip may not contain every risk level.
LOG_LOSS_SCORER = make_scorer(log_loss, response_method="predict_proba", greater_is_better=False, labels=[0, 1, 2, 3])

SEARCH_SPACE = {
    "model__iterations": randint(150, 600),
    "model__learning_rate": loguniform(0.02, 0.2),
    "model__depth": randint(3, 8),
    "model__l2_leaf_reg": loguniform(1, 30),
    "model__random_strength": uniform(0, 2),
}


def oof_proba(estimator, X, y, groups) -> np.ndarray:
    """Out-of-fold probabilities, one held-out trip at a time (always 4 columns)."""
    proba = np.zeros((len(y), 4))
    for tr, te in leave_one_trip_out(groups):
        m = clone(estimator).fit(X.iloc[tr], y.iloc[tr])
        p = m.predict_proba(X.iloc[te])
        proba[np.ix_(te, m.classes_ if hasattr(m, "classes_") else np.arange(p.shape[1]))] = p
    return proba


def compare(data, X, y, groups, feature_sets: dict, models: dict | None = None) -> pd.DataFrame:
    models = models or candidate_models()
    rows = []
    for fs_name, feats in feature_sets.items():
        for name, model in models.items():
            p = oof_proba(make_pipeline(model), X[feats], y, groups)
            ts = trip_scores(groups, p, y)
            rows.append({"feature_set": fs_name, "model": name, **multiclass_metrics(y, p),
                         "trip_rank_spearman": rank_agreement(ts),
                         "expert_macro_f1": multiclass_metrics(y[data.expert_verified], p[data.expert_verified.values])["macro_f1"]})
    return pd.DataFrame(rows)


def tune(X, y, groups, n_iter: int = 15) -> RandomizedSearchCV:
    base = candidate_models()[FINAL_FAMILY]
    search = RandomizedSearchCV(make_pipeline(base), SEARCH_SPACE, n_iter=n_iter, scoring=LOG_LOSS_SCORER,
                                cv=leave_one_trip_out(groups), random_state=config.RANDOM_STATE, n_jobs=1, refit=True)
    return search.fit(X, y)


def calibrated(estimator, groups):
    return CalibratedClassifierCV(estimator, method="isotonic", cv=leave_one_trip_out(groups))


def calibrated_oof(estimator, X, y, groups) -> np.ndarray:
    """Nested: for each held-out trip, calibrate on the remaining trips only."""
    proba = np.zeros((len(y), 4))
    for tr, te in leave_one_trip_out(groups):
        m = calibrated(clone(estimator), groups.iloc[tr].reset_index(drop=True))
        m.fit(X.iloc[tr].reset_index(drop=True), y.iloc[tr].reset_index(drop=True))
        proba[np.ix_(te, m.classes_)] = m.predict_proba(X.iloc[te])
    return proba


def fit_final(estimator, X, y, groups, features, extra_meta=None) -> dict:
    """Fit on every labeled trip. No post-hoc calibration: notebook 09 shows it does not transfer across trips."""
    model = clone(estimator).fit(X[features], y)
    artifact = {"model": model, "features": features, "metadata": {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_trips": sorted(groups.unique().tolist()), "train_rows": int(len(y)),
        "cost_matrix": config.COST_MATRIX, **(extra_meta or {})}}
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, config.FINAL_MODEL_PATH)
    return artifact


if __name__ == "__main__":
    data, X, y, g = labeled_xy(load_trips())
    search = tune(X[FINAL_FEATURES], y, g)
    est = search.best_estimator_
    p = oof_proba(est, X[FINAL_FEATURES], y, g)
    print(json.dumps(multiclass_metrics(y, p), indent=2))
    fit_final(est, X, y, g, FINAL_FEATURES, {"model_family": FINAL_FAMILY, "best_params": search.best_params_})
