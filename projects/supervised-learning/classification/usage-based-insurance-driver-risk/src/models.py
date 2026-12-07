"""Candidate model zoo. Imputation + scaling live inside each pipeline."""
from __future__ import annotations

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config

RS = config.RANDOM_STATE


def candidate_models() -> dict:
    return {
        "Dummy (prior)": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RS),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, class_weight="balanced", random_state=RS),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                                                n_jobs=4, random_state=RS),
        "HistGradientBoosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=RS),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.9,
                                 colsample_bytree=0.9, n_jobs=4, random_state=RS),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced",
                                   n_jobs=4, verbose=-1, random_state=RS),
        "CatBoost": CatBoostClassifier(iterations=300, depth=6, learning_rate=0.08, auto_class_weights="Balanced",
                                       thread_count=4, verbose=0, random_seed=RS,
                                       allow_writing_files=False),
    }


def make_pipeline(model) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", model),
    ])
