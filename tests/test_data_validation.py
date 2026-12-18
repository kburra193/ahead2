"""Validation of the generated datasets and policy documents."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import generate_data as gd  # noqa: E402

RAW = ROOT / "data" / "raw"
POLICIES = {
    "RET-001": "RET-001_customer_retention.txt",
    "ESC-001": "ESC-001_escalation.txt",
    "DIS-001": "DIS-001_discount_approval.txt",
    "SEC-001": "SEC-001_data_privacy.txt",
    "INC-001": "INC-001_incident_response.txt",
}


def _load(name: str) -> pd.DataFrame:
    path = RAW / name
    assert path.exists(), f"{path} is missing. Run: python scripts/generate_data.py"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def training() -> pd.DataFrame:
    return _load("churn_training.csv")


@pytest.fixture(scope="module")
def scoring() -> pd.DataFrame:
    return _load("churn_scoring.csv")


def test_row_counts_and_columns(training, scoring):
    assert len(training) == 10_000
    assert len(scoring) == 2_000
    assert list(training.columns) == gd.FEATURE_COLUMNS + ["Churned"]
    assert list(scoring.columns) == gd.FEATURE_COLUMNS


def test_no_missing_values(training, scoring):
    assert not training.isna().any().any()
    assert not scoring.isna().any().any()


def test_ids_unique_and_not_overlapping(training, scoring):
    for frame in (training, scoring):
        assert frame["CustomerID"].is_unique
        assert frame["CustomerID"].str.fullmatch(r"CUST-\d{6}").all()
    assert set(training["CustomerID"]).isdisjoint(scoring["CustomerID"])


def test_target_is_binary_and_rate_in_range(training, scoring):
    assert set(training["Churned"].unique()) == {0, 1}
    assert 0.15 <= training["Churned"].mean() <= 0.25
    assert "Churned" not in scoring.columns


@pytest.mark.parametrize("dataset", ["training", "scoring"])
def test_value_ranges(dataset, request):
    f = request.getfixturevalue(dataset)
    assert set(f["Industry"]) <= set(gd.INDUSTRIES)
    assert set(f["Segment"]) <= set(gd.SEGMENTS)
    assert set(f["Region"]) <= set(gd.REGIONS)
    assert f["TenureMonths"].between(1, 144).all()
    assert f["AnnualRecurringRevenue"].between(3_000, 2_500_000).all()
    assert f["ProductUsageRate"].between(0, 1).all()
    assert (f["ActiveUsers"] >= 1).all()
    assert (f["SupportTickets90Days"] >= 0).all()
    assert f["CriticalTickets"].between(0, f["SupportTickets90Days"]).all()
    assert f["CSAT"].between(1, 5).all()
    assert f["NPS"].between(-100, 100).all()
    assert f["PaymentDelayDays"].between(0, 120).all()
    assert f["DaysUntilRenewal"].between(1, 365).all()
    assert f["UsageTrend90Days"].between(-0.8, 0.8).all()


def test_label_windows_close_before_scoring(training, scoring):
    train_dates = pd.to_datetime(training["ObservationDate"])
    score_dates = pd.to_datetime(scoring["ObservationDate"])
    window = pd.Timedelta(days=gd.LABEL_WINDOW_DAYS)
    assert train_dates.max() + window < score_dates.min()


def test_no_single_feature_nearly_determines_target(training):
    """Leakage screen: rank AUC of each numeric feature must stay moderate."""
    y = training["Churned"]
    positives, negatives = y.sum(), len(y) - y.sum()
    for column in training[gd.FEATURE_COLUMNS].select_dtypes("number").columns:
        ranks = training[column].rank()
        auc = (ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)
        assert max(auc, 1 - auc) < 0.80, f"{column} AUC={auc:.3f}"


def test_expected_churn_patterns(training):
    def rate(mask):
        return training.loc[mask, "Churned"].mean()

    assert rate(training["DaysUntilRenewal"] <= 90) > 1.5 * rate(training["DaysUntilRenewal"] > 90)
    assert rate(training["ProductUsageRate"] < 0.35) > 1.5 * rate(training["ProductUsageRate"] > 0.75)
    assert rate(training["UsageTrend90Days"] < -0.2) > 1.5 * rate(training["UsageTrend90Days"] > 0.05)
    assert rate(training["CriticalTickets"] >= 2) > rate(training["CriticalTickets"] == 0)
    assert rate(training["PaymentDelayDays"] > 30) > rate(training["PaymentDelayDays"] == 0)
    assert rate(training["CSAT"] < 3) > rate(training["CSAT"] >= 4)


def test_scoring_distribution_matches_training(training, scoring):
    for column in training[gd.FEATURE_COLUMNS].select_dtypes("number").columns:
        difference = abs(training[column].mean() - scoring[column].mean())
        assert difference / training[column].std() < 0.1, column


def test_generation_is_reproducible(tmp_path):
    for path in gd.write_datasets(tmp_path, seed=gd.DEFAULT_SEED):
        assert path.read_bytes() == (RAW / path.name).read_bytes(), path.name


def test_different_seed_changes_data():
    first, _ = gd.generate_datasets(seed=1)
    second, _ = gd.generate_datasets(seed=2)
    assert not np.array_equal(first["ProductUsageRate"], second["ProductUsageRate"])


@pytest.mark.parametrize("policy_id,filename", POLICIES.items())
def test_policy_documents(policy_id, filename):
    text = (ROOT / "knowledge" / filename).read_text(encoding="utf-8")
    assert f"Policy ID: {policy_id}" in text
    assert "Version:" in text
    assert "SYNTHETIC" in text
    for heading in ("APPROVAL", "ESCALATION", "PROCEDURE"):
        assert heading in text, f"{filename} lacks {heading}"
