"""Integration checks on the real artifacts and predictions.
Run scripts/train_model.py and scripts/score_customers.py first."""

import numpy as np
import pandas as pd
import pytest

from retentioniq import artifacts, config as C, data, evaluation as ev
from retentioniq.predictor import OUTPUT_COLUMNS, ChurnPredictor
from retentioniq.risk import risk_level


def _need(path):
    assert path.exists(), f"{path} missing. Run scripts/train_model.py and scripts/score_customers.py"


@pytest.fixture(scope="module")
def report():
    _need(C.MODELS_DIR / artifacts.METRICS_FILE)
    return artifacts.read_json(C.MODELS_DIR / artifacts.METRICS_FILE)


@pytest.fixture(scope="module")
def predictions():
    _need(C.PREDICTIONS_PATH)
    return pd.read_csv(C.PREDICTIONS_PATH)


@pytest.fixture(scope="module")
def predictor():
    _need(C.MODELS_DIR / artifacts.PIPELINE_FILE)
    return ChurnPredictor.load()


def test_all_artifacts_saved():
    for name in (artifacts.PIPELINE_FILE, artifacts.THRESHOLD_FILE, artifacts.SCHEMA_FILE,
                 artifacts.METADATA_FILE, artifacts.METRICS_FILE):
        _need(C.MODELS_DIR / name)
    schema = artifacts.read_json(C.MODELS_DIR / artifacts.SCHEMA_FILE)
    assert schema["feature_order"] == C.FEATURES
    assert C.ID_COLUMN in schema["excluded_columns"] and C.DATE_COLUMN in schema["excluded_columns"]


def test_selection_follows_validation_metrics(report):
    val = report["validation_at_0.5"]
    best = max(val, key=lambda n: (val[n]["pr_auc"], val[n]["roc_auc"]))
    assert report["selected_model"] == best
    assert set(val) == {"logistic_regression", "random_forest", "xgboost"}


def test_threshold_comes_from_validation_and_is_reproducible(report, predictor):
    s = data.chronological_split(data.load_training())
    X = s.validation[C.FEATURES]
    proba = predictor.pipeline.predict_proba(X)[:, 1]
    recomputed = ev.select_threshold(s.validation[C.TARGET_COLUMN], proba)
    assert recomputed["threshold"] == pytest.approx(report["selected_threshold"]["threshold"], abs=1e-4)
    assert predictor.threshold == report["selected_threshold"]["threshold"]


def test_test_metrics_match_recomputation(report, predictor):
    s = data.chronological_split(data.load_training())
    proba = predictor.pipeline.predict_proba(s.test[C.FEATURES])[:, 1]
    m = ev.compute_metrics(s.test[C.TARGET_COLUMN], proba, predictor.threshold)
    for key in ("roc_auc", "pr_auc", "precision", "recall", "f1", "accuracy"):
        assert m[key] == pytest.approx(report["test"]["metrics"][key], abs=1e-4)
    assert report["test"]["metrics"]["roc_auc"] > 0.7


def test_shap_verification_passed(report):
    assert report["shap_verification"]["all_checks_passed"]


def test_prediction_shape_columns_and_ids(predictions):
    scoring = pd.read_csv(C.SCORING_PATH)
    assert len(predictions) == 2000
    assert list(predictions.columns) == list(scoring.columns) + OUTPUT_COLUMNS
    assert list(predictions[C.ID_COLUMN]) == list(scoring[C.ID_COLUMN])
    assert C.TARGET_COLUMN not in predictions.columns
    pd.testing.assert_frame_equal(predictions[scoring.columns], scoring, check_dtype=False)


def test_prediction_values_follow_business_rules(predictions, predictor):
    p = predictions["ChurnProbability"]
    assert p.between(0, 1).all() and not predictions.isna().any().any()
    assert (predictions["RiskLevel"] == risk_level(p)).all()
    assert set(predictions["RiskLevel"]) <= {"High", "Medium", "Low"}
    assert (predictions["PredictedChurn"] == (p >= predictor.threshold).astype(int)).all()
    exact = predictions["AnnualRecurringRevenue"] * p
    assert (predictions["ExpectedARRAtRisk"] - exact).abs().max() <= 0.005 + 1e-6
    assert (predictions["ModelVersion"] == predictor.model_version).all()
    assert predictions["PredictionDate"].nunique() == 1


def test_drivers_are_valid_features(predictions):
    valid = set(C.FEATURES) | {C.NO_DRIVER}
    for column in ("TopRiskDriver1", "TopRiskDriver2", "TopRiskDriver3"):
        assert set(predictions[column]) <= valid
    assert (predictions["TopRiskDriver1"] != C.NO_DRIVER)[predictions["RiskLevel"] == "High"].all()
    same = predictions[["TopRiskDriver1", "TopRiskDriver2"]]
    assert not ((same.TopRiskDriver1 == same.TopRiskDriver2) & (same.TopRiskDriver1 != C.NO_DRIVER)).any()


def test_saved_model_reproduces_predictions(predictions, predictor):
    scoring = data.load_scoring()
    assert np.allclose(predictor.predict_proba(scoring), predictions["ChurnProbability"], atol=1e-6)


def test_risky_customers_are_explained_sensibly(predictions):
    low_usage = predictions[(predictions.RiskLevel == "High") & (predictions.ProductUsageRate < 0.3)]
    drivers = low_usage[["TopRiskDriver1", "TopRiskDriver2", "TopRiskDriver3"]]
    assert len(low_usage) > 0
    assert (drivers == "ProductUsageRate").any(axis=1).mean() > 0.8


def test_score_rejects_bad_input(predictor):
    scoring = data.load_scoring().head(3)
    with pytest.raises(ValueError):
        predictor.score(scoring.drop(columns=["NPS"]))
