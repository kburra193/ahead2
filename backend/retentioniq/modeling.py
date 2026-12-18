"""Candidate models. Hyperparameters are fixed and identical across runs, so
the validation comparison is not biased by per-model tuning on validation data."""

from __future__ import annotations

from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from . import config as C
from .preprocessing import build_preprocessor

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def candidate_estimators(seed: int = C.RANDOM_STATE) -> dict[str, ClassifierMixin]:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, max_features="sqrt",
            n_jobs=-1, random_state=seed,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, reg_lambda=2.0,
            eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=seed,
        ),
    }


def build_pipeline(estimator: ClassifierMixin) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
