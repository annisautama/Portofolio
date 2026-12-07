"""Candidate model zoo. Every model is wrapped with the same preprocessing pipeline."""
from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config
from src.preprocessing import build_preprocessor


def candidate_models(scale_pos_weight: float = 1.0) -> dict:
    rs = config.RANDOM_STATE
    return {
        "Dummy (prior)": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=rs
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, class_weight="balanced", random_state=rs
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=rs,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=300, class_weight="balanced", random_state=rs
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.9,
            colsample_bytree=0.9, scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr", n_jobs=-1, random_state=rs,
        ),
    }


def make_pipeline(model, numeric_features=None, categorical_features=None) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor(numeric_features, categorical_features)),
            ("model", model),
        ]
    )
