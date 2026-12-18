"""SHAP explanations, aggregated from encoded columns back to business features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from . import config as C
from .preprocessing import feature_to_source, select_features

BACKGROUND_ROWS = 500


def _is_probability_model(model) -> bool:
    return isinstance(model, RandomForestClassifier)


def output_space(model) -> str:
    """Units of the SHAP values: probability for forests, log-odds otherwise."""
    return "probability" if _is_probability_model(model) else "log-odds"


def model_output(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """The quantity SHAP decomposes: P(churn) for forests, logit otherwise."""
    p = pipeline.predict_proba(select_features(X))[:, 1]
    if _is_probability_model(pipeline.named_steps["model"]):
        return p
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


class ChurnExplainer:
    """Explains a fitted preprocess+model pipeline.

    Positive contributions raise churn risk; negative ones lower it.
    """

    def __init__(self, pipeline: Pipeline, background: pd.DataFrame | None = None):
        self.pipeline = pipeline
        self.preprocessor = pipeline.named_steps["preprocess"]
        self.model = pipeline.named_steps["model"]
        names = list(self.preprocessor.get_feature_names_out())
        self.encoded_names = names
        self.source = feature_to_source(names)
        self.features = [f for f in C.FEATURES]

        if isinstance(self.model, LogisticRegression):
            if background is None:
                raise ValueError("A background sample is required for a linear model")
            self._explainer = shap.LinearExplainer(self.model, background.to_numpy())
        else:
            self._explainer = shap.TreeExplainer(self.model)

    def encode(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.preprocessor.transform(select_features(X))

    def encoded_shap(self, X: pd.DataFrame) -> np.ndarray:
        encoded = self.encode(X)
        values = self._explainer.shap_values(encoded.to_numpy(), check_additivity=False) \
            if not isinstance(self.model, LogisticRegression) \
            else self._explainer.shap_values(encoded.to_numpy())
        if isinstance(values, list):  # older shap: one array per class
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:  # (rows, features, classes)
            values = values[:, :, 1]
        return values

    def base_value(self) -> float:
        base = np.asarray(self._explainer.expected_value, dtype=float).ravel()
        return float(base[-1])

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP value per original feature (one-hot columns summed)."""
        values = self.encoded_shap(X)
        frame = pd.DataFrame(values, columns=self.encoded_names, index=X.index)
        grouped = frame.T.groupby(self.source).sum().T
        return grouped[self.features]


def background_sample(pipeline: Pipeline, X_train: pd.DataFrame,
                      n: int = BACKGROUND_ROWS, seed: int = C.RANDOM_STATE) -> pd.DataFrame:
    sample = X_train.sample(min(n, len(X_train)), random_state=seed)
    return pipeline.named_steps["preprocess"].transform(select_features(sample))


def verify_explanations(explainer: ChurnExplainer, X: pd.DataFrame) -> dict:
    """Check that SHAP values are additive and point the right way."""
    contribs = explainer.contributions(X)
    reconstructed = explainer.base_value() + contribs.sum(axis=1).to_numpy()
    actual = model_output(explainer.pipeline, X)
    additivity_error = float(np.max(np.abs(reconstructed - actual)))

    directions = {}
    for feature, expected in C.EXPECTED_SHAP_DIRECTION.items():
        rho = float(spearmanr(X[feature], contribs[feature]).statistic)
        directions[feature] = {
            "expected_sign": expected,
            "spearman_value_vs_shap": round(rho, 3),
            "passes": bool(np.sign(rho) == expected and abs(rho) > 0.2),
        }

    # Counterfactual: moving a customer toward the healthy value should lower
    # both the predicted probability and that feature's contribution.
    safer = {
        "ProductUsageRate": lambda s: (s + 0.25).clip(upper=1.0),
        "CriticalTickets": lambda s: s * 0,
        "PaymentDelayDays": lambda s: s * 0,
        "UsageTrend90Days": lambda s: (s + 0.2).clip(upper=0.8),
    }
    counterfactual = {}
    before = explainer.pipeline.predict_proba(select_features(X))[:, 1]
    for feature, shift in safer.items():
        changed = X.copy()
        changed[feature] = shift(changed[feature])
        after = explainer.pipeline.predict_proba(select_features(changed))[:, 1]
        shap_after = explainer.contributions(changed)[feature]
        counterfactual[feature] = {
            "mean_probability_change": round(float((after - before).mean()), 4),
            "mean_shap_change": round(float((shap_after - contribs[feature]).mean()), 4),
            "passes": bool((after - before).mean() < 0 and (shap_after - contribs[feature]).mean() < 0),
        }

    importance = contribs.abs().mean().sort_values(ascending=False)
    passed = (
        additivity_error < 1e-3
        and all(d["passes"] for d in directions.values())
        and all(d["passes"] for d in counterfactual.values())
    )
    return {
        "shap_units": output_space(explainer.model),
        "rows_checked": int(len(X)),
        "base_value": round(explainer.base_value(), 4),
        "max_additivity_error": round(additivity_error, 8),
        "direction_checks": directions,
        "counterfactual_checks": counterfactual,
        "mean_abs_shap": {k: round(float(v), 4) for k, v in importance.items()},
        "all_checks_passed": bool(passed),
    }
