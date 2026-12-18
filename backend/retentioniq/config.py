"""Central configuration: paths, feature definitions and business thresholds."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PREDICTIONS_DIR = ROOT / "data" / "predictions"
MODELS_DIR = ROOT / "models"
CHARTS_DIR = ROOT / "docs" / "charts"
DOCS_DIR = ROOT / "docs"

TRAINING_PATH = RAW_DIR / "churn_training.csv"
SCORING_PATH = RAW_DIR / "churn_scoring.csv"
PREDICTIONS_PATH = PREDICTIONS_DIR / "churn_predictions.csv"

RANDOM_STATE = 42
MODEL_SERIES_VERSION = "1.0.0"

ID_COLUMN = "CustomerID"
DATE_COLUMN = "ObservationDate"
TARGET_COLUMN = "Churned"
EXCLUDED_COLUMNS = [ID_COLUMN, DATE_COLUMN]

NUMERIC_FEATURES = [
    "TenureMonths", "AnnualRecurringRevenue", "ProductUsageRate", "ActiveUsers",
    "SupportTickets90Days", "CriticalTickets", "CSAT", "NPS",
    "PaymentDelayDays", "DaysUntilRenewal", "UsageTrend90Days",
]
# Right-skewed counts and money: log1p before scaling.
LOG_FEATURES = ["AnnualRecurringRevenue", "ActiveUsers"]
CATEGORICAL_FEATURES = ["Industry", "Segment", "Region"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Plausible bounds used for input validation (not for clipping).
NUMERIC_BOUNDS = {
    "TenureMonths": (0, 600),
    "AnnualRecurringRevenue": (0, 1e9),
    "ProductUsageRate": (0, 1),
    "ActiveUsers": (0, 1e7),
    "SupportTickets90Days": (0, 10_000),
    "CriticalTickets": (0, 10_000),
    "CSAT": (1, 5),
    "NPS": (-100, 100),
    "PaymentDelayDays": (0, 3650),
    "DaysUntilRenewal": (0, 3650),
    "UsageTrend90Days": (-1, 10),
}

LABEL_WINDOW_DAYS = 90
EMBARGO_DAYS = 90
TRAIN_FRACTION = 0.60
VALIDATION_FRACTION = 0.20  # the remainder is the test partition

HIGH_RISK_THRESHOLD = 0.70
MEDIUM_RISK_THRESHOLD = 0.30
TOP_DRIVER_COUNT = 3
NO_DRIVER = "No significant driver"  # not "None": pandas parses that as NaN
# A feature counts as a risk driver only if it raises risk by at least this much
# (log-odds units; probability-scale models use the second value).
MIN_DRIVER_CONTRIBUTION = {"log-odds": 0.05, "probability": 0.01}

# Direction a feature should push churn risk when its value rises.
# Used to verify SHAP explanations against the business meaning.
EXPECTED_SHAP_DIRECTION = {
    "ProductUsageRate": -1,
    "UsageTrend90Days": -1,
    "CriticalTickets": +1,
    "CSAT": -1,
    "NPS": -1,
    "PaymentDelayDays": +1,
    "DaysUntilRenewal": -1,
}
