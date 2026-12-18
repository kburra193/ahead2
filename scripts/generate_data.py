"""Generate the synthetic RetentionIQ churn datasets.

Outputs
    data/raw/churn_training.csv  historical snapshots with the Churned label
    data/raw/churn_scoring.csv   current snapshots without a label

Temporal contract
    Every feature is measured as of ObservationDate. Churned = 1 means the
    customer churned in the 90 days after ObservationDate. Training dates end
    early enough that every label window has closed before the scoring date.

Usage
    python scripts/generate_data.py [--seed 42] [--output-dir data/raw]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_SEED = 42

N_TRAINING = 10_000
N_SCORING = 2_000
TRAINING_ID_START = 100_001
SCORING_ID_START = 200_001

LABEL_WINDOW_DAYS = 90
TRAINING_START = pd.Timestamp("2024-01-01")
TRAINING_END = pd.Timestamp("2026-08-31")
SCORING_DATE = pd.Timestamp("2026-12-01")
TARGET_CHURN_RATE = 0.19

FEATURE_COLUMNS = [
    "CustomerID", "ObservationDate", "Industry", "Segment", "Region",
    "TenureMonths", "AnnualRecurringRevenue", "ProductUsageRate",
    "ActiveUsers", "SupportTickets90Days", "CriticalTickets", "CSAT", "NPS",
    "PaymentDelayDays", "DaysUntilRenewal", "UsageTrend90Days",
]
TARGET_COLUMN = "Churned"

INDUSTRIES = {
    "Technology": 0.22, "Financial Services": 0.17, "Healthcare": 0.15,
    "Manufacturing": 0.14, "Retail": 0.13, "Professional Services": 0.11,
    "Education": 0.08,
}
REGIONS = {"North America": 0.45, "EMEA": 0.30, "APAC": 0.18, "LATAM": 0.07}
SEGMENTS = {"SMB": 0.55, "Mid-Market": 0.32, "Enterprise": 0.13}
# Segment -> (median ARR, minimum ARR, maximum ARR, median licensed seats), USD
SEGMENT_PROFILE = {
    "SMB": (18_000, 3_000, 60_000, 25),
    "Mid-Market": (95_000, 40_000, 300_000, 130),
    "Enterprise": (480_000, 220_000, 2_500_000, 600),
}


def _categorical(rng: np.random.Generator, weights: dict[str, float], n: int) -> np.ndarray:
    return rng.choice(list(weights), size=n, p=list(weights.values()))


def generate_features(
    rng: np.random.Generator, dates: pd.DatetimeIndex, id_start: int
) -> pd.DataFrame:
    """Draw one snapshot per customer.

    A hidden "health" factor links usage, support and sentiment so the features
    are correlated. It is never written to the output.
    """
    n = len(dates)
    health = rng.normal(0.0, 1.0, n)
    segment = _categorical(rng, SEGMENTS, n)

    median_arr, min_arr, max_arr, median_seats = (
        np.array([SEGMENT_PROFILE[s][i] for s in segment], dtype=float)
        for i in range(4)
    )
    arr = np.clip(median_arr * rng.lognormal(0.0, 0.45, n), min_arr, max_arr)
    tenure = np.clip(np.rint(rng.gamma(2.0, 16.0, n)), 1, 144).astype(int)

    usage = 1 / (1 + np.exp(-(0.35 + 0.80 * health + rng.normal(0, 0.55, n))))
    seats = median_seats * (arr / median_arr) ** 0.7 * rng.lognormal(0.0, 0.25, n)
    active_users = np.maximum(1, np.rint(seats * usage)).astype(int)
    trend = np.clip(0.01 + 0.09 * health + rng.normal(0, 0.13, n), -0.80, 0.80)

    size_factor = pd.Series(segment).map({"SMB": 0.8, "Mid-Market": 1.2, "Enterprise": 1.9})
    ticket_rate = 3.0 * size_factor.to_numpy() * np.exp(-0.28 * health)
    tickets = rng.poisson(ticket_rate * rng.gamma(4.0, 0.25, n))
    critical = rng.binomial(tickets, 1 / (1 + np.exp(2.3 + 0.55 * health)))

    csat = np.clip(3.9 + 0.42 * health - 0.08 * critical + rng.normal(0, 0.42, n), 1, 5)
    nps = np.clip(np.rint(22 + 25 * health + rng.normal(0, 22, n)), -100, 100).astype(int)

    late_probability = 1 / (1 + np.exp(1.1 + 0.6 * health))
    delay = np.where(
        rng.random(n) < late_probability, np.rint(rng.gamma(1.6, 11.0, n)), 0
    )
    delay = np.clip(delay, 0, 120).astype(int)
    days_until_renewal = rng.integers(1, 366, n)

    return pd.DataFrame(
        {
            "CustomerID": [f"CUST-{i}" for i in range(id_start, id_start + n)],
            "ObservationDate": dates.strftime("%Y-%m-%d"),
            "Industry": _categorical(rng, INDUSTRIES, n),
            "Segment": segment,
            "Region": _categorical(rng, REGIONS, n),
            "TenureMonths": tenure,
            "AnnualRecurringRevenue": np.round(arr, 2),
            "ProductUsageRate": np.round(usage, 4),
            "ActiveUsers": active_users,
            "SupportTickets90Days": tickets.astype(int),
            "CriticalTickets": critical.astype(int),
            "CSAT": np.round(csat, 1),
            "NPS": nps,
            "PaymentDelayDays": delay,
            "DaysUntilRenewal": days_until_renewal.astype(int),
            "UsageTrend90Days": np.round(trend, 4),
        },
        columns=FEATURE_COLUMNS,
    )


def churn_log_odds(features: pd.DataFrame) -> np.ndarray:
    """Churn drivers, built from observed features only (intercept excluded)."""
    f = features
    renewal_near = (f["DaysUntilRenewal"] <= LABEL_WINDOW_DAYS).to_numpy()
    low_usage = np.maximum(0, 0.55 - f["ProductUsageRate"]).to_numpy()
    decline = np.maximum(0, -f["UsageTrend90Days"]).to_numpy()

    score = (
        -1.3 * (f["ProductUsageRate"] - 0.58).to_numpy()
        + 2.2 * low_usage
        + 3.2 * decline
        + 0.28 * np.minimum(f["CriticalTickets"], 5).to_numpy()
        + 0.03 * np.minimum(f["SupportTickets90Days"], 20).to_numpy()
        - 0.55 * (f["CSAT"] - 3.9).to_numpy()
        - 0.010 * (f["NPS"] - 22).to_numpy()
        + 0.022 * np.minimum(f["PaymentDelayDays"], 60).to_numpy()
        - 0.010 * (np.minimum(f["TenureMonths"], 60) - 30).to_numpy()
        + 1.15 * renewal_near
        + 1.6 * decline * renewal_near
        + f["Segment"].map({"SMB": 0.25, "Mid-Market": 0.0, "Enterprise": -0.30}).to_numpy()
    )
    return np.asarray(score, dtype=float)


def _calibrate_intercept(log_odds: np.ndarray, target_rate: float) -> float:
    """Bisect for the intercept whose mean churn probability equals the target."""
    low, high = -15.0, 15.0
    for _ in range(80):
        mid = (low + high) / 2
        if np.mean(1 / (1 + np.exp(-(log_odds + mid)))) > target_rate:
            high = mid
        else:
            low = mid
    return (low + high) / 2


def generate_datasets(seed: int = DEFAULT_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (training, scoring). The same seed always gives the same frames."""
    train_seed, scoring_seed, label_seed = np.random.SeedSequence(seed).spawn(3)

    train_rng = np.random.default_rng(train_seed)
    span = (TRAINING_END - TRAINING_START).days
    offsets = train_rng.integers(0, span + 1, N_TRAINING)
    train_dates = pd.DatetimeIndex(TRAINING_START + pd.to_timedelta(offsets, unit="D"))
    training = generate_features(train_rng, train_dates, TRAINING_ID_START)

    label_rng = np.random.default_rng(label_seed)
    # Unobserved causes (budget cuts, mergers, champion leaving) keep labels noisy.
    log_odds = churn_log_odds(training) + label_rng.normal(0, 0.6, N_TRAINING)
    intercept = _calibrate_intercept(log_odds, TARGET_CHURN_RATE)
    probability = 1 / (1 + np.exp(-(log_odds + intercept)))
    training[TARGET_COLUMN] = (label_rng.random(N_TRAINING) < probability).astype(int)

    scoring = generate_features(
        np.random.default_rng(scoring_seed),
        pd.DatetimeIndex([SCORING_DATE] * N_SCORING),
        SCORING_ID_START,
    )
    return training, scoring


def write_datasets(output_dir: Path, seed: int = DEFAULT_SEED) -> tuple[Path, Path]:
    training, scoring = generate_datasets(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_path = output_dir / "churn_training.csv"
    scoring_path = output_dir / "churn_scoring.csv"
    training.to_csv(training_path, index=False, lineterminator="\n")
    scoring.to_csv(scoring_path, index=False, lineterminator="\n")
    return training_path, scoring_path


def print_report(training: pd.DataFrame, scoring: pd.DataFrame) -> None:
    print(f"Training: {training.shape[0]:,} rows x {training.shape[1]} columns")
    print(f"Scoring:  {scoring.shape[0]:,} rows x {scoring.shape[1]} columns")
    print(f"Historical churn rate: {training[TARGET_COLUMN].mean():.2%}")

    renewal = np.where(training["DaysUntilRenewal"] <= 90, "<=90 days", ">90 days")
    usage = pd.cut(training["ProductUsageRate"], [0, 0.35, 0.55, 0.75, 1.0])
    trend = pd.cut(training["UsageTrend90Days"], [-1, -0.2, -0.05, 0.05, 1])
    for title, key in [
        ("Segment", training["Segment"]),
        ("Renewal window", pd.Series(renewal, index=training.index)),
        ("Product usage", usage),
        ("Usage trend", trend),
        ("Critical tickets (capped at 3)", training["CriticalTickets"].clip(upper=3)),
    ]:
        table = training.groupby(key, observed=True)[TARGET_COLUMN].agg(["size", "mean"])
        table.columns = ["customers", "churn_rate"]
        print(f"\nChurn by {title}\n{table.round(3).to_string()}")

    numeric = training[FEATURE_COLUMNS].select_dtypes("number").columns
    comparison = pd.DataFrame(
        {
            "train_mean": training[numeric].mean(),
            "train_min": training[numeric].min(),
            "train_max": training[numeric].max(),
            "scoring_mean": scoring[numeric].mean(),
            "retained_mean": training.loc[training[TARGET_COLUMN] == 0, numeric].mean(),
            "churned_mean": training.loc[training[TARGET_COLUMN] == 1, numeric].mean(),
        }
    )
    print(f"\nNumeric distributions\n{comparison.round(2).to_string()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--seed", type=int,
        default=int(os.environ.get("RETENTIONIQ_SEED", DEFAULT_SEED)),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    training_path, scoring_path = write_datasets(args.output_dir, args.seed)
    print(f"Seed {args.seed}\nWrote {training_path}\nWrote {scoring_path}\n")
    print_report(pd.read_csv(training_path), pd.read_csv(scoring_path))


if __name__ == "__main__":
    main()
