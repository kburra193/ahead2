"""Fast unit tests for the Phase 2A modules. They need no saved artifacts."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import generate_data as gd
from retentioniq import config as C
from retentioniq import data, evaluation as ev, explain, modeling
from retentioniq.preprocessing import build_preprocessor, feature_to_source, select_features
from retentioniq.risk import expected_arr_at_risk, risk_level, top_drivers


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    training, _ = gd.generate_datasets(seed=7)
    training[C.DATE_COLUMN] = pd.to_datetime(training[C.DATE_COLUMN])
    return training.sort_values(C.DATE_COLUMN, kind="stable").reset_index(drop=True)


# --- splits -----------------------------------------------------------------
def test_split_is_chronological_with_embargo(frame):
    s = data.chronological_split(frame)
    assert s.train[C.DATE_COLUMN].max() < s.validation[C.DATE_COLUMN].min()
    assert s.validation[C.DATE_COLUMN].max() < s.test[C.DATE_COLUMN].min()
    gap = pd.Timedelta(days=90)
    assert s.validation[C.DATE_COLUMN].min() - s.train[C.DATE_COLUMN].max() >= gap
    assert s.test[C.DATE_COLUMN].min() - s.validation[C.DATE_COLUMN].max() >= gap


def test_split_partitions_are_disjoint_and_ordered(frame):
    s = data.chronological_split(frame)
    ids = [set(p[C.ID_COLUMN]) for p in (s.train, s.validation, s.test)]
    assert not (ids[0] & ids[1]) and not (ids[1] & ids[2]) and not (ids[0] & ids[2])
    assert len(s.train) > len(s.validation) > 0 and len(s.test) > 0


def test_label_windows_do_not_reach_next_partition(frame):
    s = data.chronological_split(frame)
    window = pd.Timedelta(days=C.LABEL_WINDOW_DAYS)
    assert s.train[C.DATE_COLUMN].max() + window < s.validation[C.DATE_COLUMN].min()
    assert s.validation[C.DATE_COLUMN].max() + window < s.test[C.DATE_COLUMN].min()


def test_split_rejects_short_date_range(frame):
    short = frame[frame[C.DATE_COLUMN] < frame[C.DATE_COLUMN].min() + pd.Timedelta(days=120)]
    with pytest.raises(ValueError):
        data.chronological_split(short)


# --- features and preprocessing ---------------------------------------------
def test_features_exclude_identifiers_dates_and_target():
    assert not set(C.FEATURES) & {C.ID_COLUMN, C.DATE_COLUMN, C.TARGET_COLUMN}
    assert len(C.FEATURES) == 14


def test_preprocessor_output_clean_and_named(frame):
    pre = build_preprocessor().fit(select_features(frame))
    out = pre.transform(select_features(frame.head(50)))
    assert isinstance(out, pd.DataFrame) and not out.isna().any().any()
    mapping = feature_to_source(list(out.columns))
    assert set(mapping.values()) == set(C.FEATURES)
    assert C.ID_COLUMN not in out.columns and C.DATE_COLUMN not in out.columns


def test_preprocessor_handles_unknown_category_and_missing(frame):
    pre = build_preprocessor().fit(select_features(frame))
    row = select_features(frame.head(2)).copy()
    row.loc[row.index[0], "Industry"] = "Space Mining"
    row.loc[row.index[1], "CSAT"] = np.nan
    out = pre.transform(row)
    assert not out.isna().any().any()
    industry_cols = [c for c in out.columns if c.startswith("Industry_")]
    assert out.iloc[0][industry_cols].sum() == 0


def test_input_validation(frame):
    good = frame.head(5)
    data.validate_features(good)
    with pytest.raises(ValueError):
        data.validate_features(good.drop(columns=["CSAT"]))
    bad = good.copy()
    bad["ProductUsageRate"] = 1.7
    with pytest.raises(ValueError):
        data.validate_features(bad)


# --- evaluation ---------------------------------------------------------------
def test_metrics_on_known_values():
    y = [0, 0, 1, 1]
    m = ev.compute_metrics(y, [0.1, 0.6, 0.4, 0.9], threshold=0.5)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["precision"] == m["recall"] == m["accuracy"] == 0.5
    assert m["roc_auc"] == 0.75


def test_threshold_selection_maximizes_f1():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.normal(0.35, 0.2, 500), 0, 1)
    choice = ev.select_threshold(y, p)
    best = max(ev.compute_metrics(y, p, t)["f1"] for t in np.unique(p))
    assert choice["validation_f1"] == pytest.approx(best, abs=1e-3)


def test_threshold_uses_only_given_data():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert ev.select_threshold(y, p)["threshold"] == 0.8


# --- risk rules ---------------------------------------------------------------
def test_risk_level_boundaries():
    p = [0.0, 0.2999, 0.30, 0.6999, 0.70, 1.0]
    assert list(risk_level(p)) == ["Low", "Low", "Medium", "Medium", "High", "High"]


def test_expected_arr_at_risk():
    assert list(expected_arr_at_risk([100_000, 50_000], [0.25, 0.8])) == [25_000.0, 40_000.0]


def test_top_drivers_only_counts_meaningful_positive():
    c = pd.DataFrame({"A": [0.9, -0.5], "B": [0.4, -0.1], "C": [0.01, 0.2], "D": [-0.3, 0.0]})
    out = top_drivers(c, k=3, min_contribution=0.05)
    none = C.NO_DRIVER
    assert list(out.iloc[0]) == ["A", "B", none]
    assert list(out.iloc[1]) == ["C", none, none]


# --- explanations on a small fitted model -------------------------------------
@pytest.fixture(scope="module")
def fitted_explainer(frame):
    sample = frame.sample(3000, random_state=1)
    estimator = clone(modeling.candidate_estimators()["xgboost"]).set_params(n_estimators=120)
    pipeline = modeling.build_pipeline(estimator).fit(select_features(sample), sample[C.TARGET_COLUMN])
    return explain.ChurnExplainer(pipeline), sample.head(600)


def test_shap_is_additive_and_directionally_correct(fitted_explainer):
    explainer, rows = fitted_explainer
    report = explain.verify_explanations(explainer, rows)
    assert report["max_additivity_error"] < 1e-3
    failing = {k: v for k, v in report["direction_checks"].items() if not v["passes"]}
    assert not failing, failing
    assert report["all_checks_passed"]


def test_shap_contributions_cover_all_features(fitted_explainer):
    explainer, rows = fitted_explainer
    contribs = explainer.contributions(rows)
    assert list(contribs.columns) == C.FEATURES and len(contribs) == len(rows)


def test_logistic_and_forest_models_are_explainable(frame):
    sample = frame.sample(1500, random_state=2)
    for name in ("logistic_regression", "random_forest"):
        estimator = clone(modeling.candidate_estimators()[name])
        if name == "random_forest":
            estimator.set_params(n_estimators=40)
        pipeline = modeling.build_pipeline(estimator).fit(select_features(sample), sample[C.TARGET_COLUMN])
        background = explain.background_sample(pipeline, sample, n=100)
        explainer = explain.ChurnExplainer(pipeline, background)
        rows = sample.head(200)
        contribs = explainer.contributions(rows)
        rebuilt = explainer.base_value() + contribs.sum(axis=1).to_numpy()
        assert np.max(np.abs(rebuilt - explain.model_output(pipeline, rows))) < 1e-2, name
