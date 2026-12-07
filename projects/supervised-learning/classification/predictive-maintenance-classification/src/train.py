"""End-to-end training: tune -> calibrate -> pick cost-optimal threshold -> evaluate -> persist.

Run from the project root:  python -m src.train
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from src import config
from src.data_loader import load_raw
from src.evaluate import classification_metrics
from src.models import make_pipeline
from src.preprocessing import prepare_xy, split
from src.threshold import optimal_threshold, threshold_sweep

SEARCH_SPACES = {
    "XGBoost": (
        lambda spw: XGBClassifier(eval_metric="aucpr", n_jobs=-1, random_state=config.RANDOM_STATE,
                                  scale_pos_weight=spw),
        {
            "model__n_estimators": randint(200, 800),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": randint(3, 8),
            "model__min_child_weight": randint(1, 8),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.6, 0.4),
            "model__reg_lambda": loguniform(0.1, 10),
        },
    ),
    "HistGradientBoosting": (
        lambda spw: HistGradientBoostingClassifier(class_weight="balanced",
                                                   random_state=config.RANDOM_STATE),
        {
            "model__learning_rate": loguniform(0.02, 0.3),
            "model__max_iter": randint(150, 600),
            "model__max_leaf_nodes": randint(8, 64),
            "model__min_samples_leaf": randint(5, 60),
            "model__l2_regularization": loguniform(1e-3, 10),
        },
    ),
}


def cv_splitter():
    return StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def scale_pos_weight(y) -> float:
    y = np.asarray(y)
    return float((y == 0).sum() / (y == 1).sum())


def tune(name: str, X_train, y_train, n_iter: int = 30) -> RandomizedSearchCV:
    factory, space = SEARCH_SPACES[name]
    search = RandomizedSearchCV(
        make_pipeline(factory(scale_pos_weight(y_train))),
        space, n_iter=n_iter, scoring="average_precision", cv=cv_splitter(),
        random_state=config.RANDOM_STATE, n_jobs=-1, refit=True,
    )
    return search.fit(X_train, y_train)


def calibrated(estimator):
    """Isotonic calibration so that probabilities can be read as real failure risk."""
    return CalibratedClassifierCV(estimator, method="isotonic", cv=cv_splitter())


def oof_probabilities(estimator, X, y):
    return cross_val_predict(estimator, X, y, cv=cv_splitter(), method="predict_proba")[:, 1]


def run(n_iter: int = 30) -> dict:
    df = load_raw()
    X, y = prepare_xy(df)
    X_train, X_test, y_train, y_test = split(X, y)

    searches = {name: tune(name, X_train, y_train, n_iter) for name in SEARCH_SPACES}
    best_name = max(searches, key=lambda n: searches[n].best_score_)
    best = searches[best_name].best_estimator_

    model = calibrated(best)
    # Threshold is chosen on out-of-fold TRAIN predictions -> the test set stays untouched.
    oof = oof_probabilities(calibrated(best), X_train, y_train)
    threshold = optimal_threshold(y_train, oof)

    model.fit(X_train, y_train)
    test_prob = model.predict_proba(X_test)[:, 1]
    metrics = classification_metrics(y_test, test_prob, threshold)
    sweep = threshold_sweep(y_test, test_prob)

    artifact = {
        "model": model,
        "threshold": threshold,
        "metadata": {
            "model_family": best_name,
            "best_params": searches[best_name].best_params_,
            "cv_pr_auc": {n: float(s.best_score_) for n, s in searches.items()},
            "features": config.MODEL_FEATURES,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "train_rows": int(len(X_train)),
            "cost_assumptions": {"fn": config.COST_FALSE_NEGATIVE, "fp": config.COST_FALSE_POSITIVE,
                                 "tp": config.COST_TRUE_POSITIVE},
        },
    }
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, config.FINAL_MODEL_PATH)
    return {"artifact": artifact, "metrics": metrics, "sweep": sweep, "test_prob": test_prob,
            "X_test": X_test, "y_test": y_test, "searches": searches}


if __name__ == "__main__":
    result = run()
    print(json.dumps(result["metrics"], indent=2))
    print("model:", result["artifact"]["metadata"]["model_family"],
          "threshold:", result["artifact"]["threshold"])
