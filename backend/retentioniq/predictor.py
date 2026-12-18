"""High-level scoring interface, intended for reuse by a FastAPI service."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .artifacts import load_model
from .data import validate_features
from .explain import ChurnExplainer, output_space
from .preprocessing import select_features
from .risk import expected_arr_at_risk, risk_level, top_drivers

OUTPUT_COLUMNS = [
    "ChurnProbability", "PredictedChurn", "RiskLevel", "ExpectedARRAtRisk",
    "TopRiskDriver1", "TopRiskDriver2", "TopRiskDriver3", "ModelVersion", "PredictionDate",
]


class ChurnPredictor:
    def __init__(self, bundle: dict):
        self.pipeline = bundle["pipeline"]
        self.threshold = float(bundle["threshold"]["threshold"])
        self.metadata = bundle["metadata"]
        self.schema = bundle["schema"]
        self.model_version = self.metadata["model_version"]
        self.explainer = ChurnExplainer(self.pipeline, bundle["background"])

    @classmethod
    def load(cls, models_dir: Path = C.MODELS_DIR) -> "ChurnPredictor":
        return cls(load_model(models_dir))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        validate_features(df)
        return self.pipeline.predict_proba(select_features(df))[:, 1]

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        validate_features(df)
        return self.explainer.contributions(df)

    def score(self, df: pd.DataFrame, prediction_date: date | None = None) -> pd.DataFrame:
        """Return the input columns plus the nine prediction columns."""
        validate_features(df)
        # Everything below derives from the published (rounded) probability, so the
        # output file is internally consistent.
        # float64 first: XGBoost returns float32, too coarse to multiply by large ARR.
        probability = np.round(self.predict_proba(df).astype(np.float64), 6)
        minimum = C.MIN_DRIVER_CONTRIBUTION[output_space(self.explainer.model)]
        drivers = top_drivers(self.contributions(df), min_contribution=minimum)
        out = df.copy()
        out["ChurnProbability"] = probability
        out["PredictedChurn"] = (probability >= self.threshold).astype(int)
        out["RiskLevel"] = risk_level(probability)
        out["ExpectedARRAtRisk"] = expected_arr_at_risk(df["AnnualRecurringRevenue"], probability)
        out = pd.concat([out, drivers.set_axis(out.index)], axis=1)
        out["ModelVersion"] = self.model_version
        out["PredictionDate"] = (prediction_date or date.today()).isoformat()
        return out
