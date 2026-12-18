"""Loading, validation and chronological splitting."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import config as C


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_features(df: pd.DataFrame) -> None:
    """Raise ValueError if df cannot be scored. Does not modify df."""
    missing = [c for c in C.FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    for column in C.NUMERIC_FEATURES:
        values = pd.to_numeric(df[column], errors="coerce")
        if values.isna().any():
            raise ValueError(f"{column} has missing or non-numeric values")
        low, high = C.NUMERIC_BOUNDS[column]
        if not values.between(low, high).all():
            raise ValueError(f"{column} has values outside [{low}, {high}]")
    for column in C.CATEGORICAL_FEATURES:
        if df[column].isna().any():
            raise ValueError(f"{column} has missing values")


def load_training(path: Path = C.TRAINING_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[C.DATE_COLUMN])
    validate_features(df)
    if set(df[C.TARGET_COLUMN].unique()) != {0, 1}:
        raise ValueError("Churned must be binary with both classes present")
    return df.sort_values(C.DATE_COLUMN, kind="stable").reset_index(drop=True)


def load_scoring(path: Path = C.SCORING_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    if C.TARGET_COLUMN in df.columns:
        raise ValueError("The scoring file must not contain the target column")
    validate_features(df)
    return df


@dataclass
class Splits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    embargo_days: int

    def summary(self) -> dict:
        out = {"embargo_days": self.embargo_days}
        for name in ("train", "validation", "test"):
            part = getattr(self, name)
            dates = part[C.DATE_COLUMN]
            out[name] = {
                "rows": int(len(part)),
                "start": dates.min().strftime("%Y-%m-%d"),
                "end": dates.max().strftime("%Y-%m-%d"),
                "churn_rate": round(float(part[C.TARGET_COLUMN].mean()), 4),
            }
        return out


def chronological_split(
    df: pd.DataFrame,
    train_fraction: float = C.TRAIN_FRACTION,
    validation_fraction: float = C.VALIDATION_FRACTION,
    embargo_days: int = C.EMBARGO_DAYS,
) -> Splits:
    """Split by ObservationDate with an embargo gap between partitions.

    A row's label covers the 90 days after its date. Each later partition starts
    at least `embargo_days` after the previous one ends, so no earlier label
    window overlaps a later partition's observation dates. Rows inside the
    embargo gaps are dropped.
    """
    dates = df[C.DATE_COLUMN].dt.normalize()
    start = dates.min()
    total_days = (dates.max() - start).days + 1
    usable = total_days - 2 * embargo_days
    if usable <= 0:
        raise ValueError("Date range too short for the requested embargo")

    train_end = start + pd.Timedelta(days=round(train_fraction * usable))
    val_start = train_end + pd.Timedelta(days=embargo_days)
    val_end = val_start + pd.Timedelta(days=round(validation_fraction * usable))
    test_start = val_end + pd.Timedelta(days=embargo_days)

    splits = Splits(
        train=df[dates < train_end].copy(),
        validation=df[(dates >= val_start) & (dates < val_end)].copy(),
        test=df[dates >= test_start].copy(),
        embargo_days=embargo_days,
    )
    verify_embargo(splits)
    return splits


def verify_embargo(splits: Splits) -> None:
    gap = pd.Timedelta(days=splits.embargo_days)
    for earlier, later in ((splits.train, splits.validation), (splits.validation, splits.test)):
        if len(earlier) == 0 or len(later) == 0:
            raise ValueError("A split is empty")
        if later[C.DATE_COLUMN].min() - earlier[C.DATE_COLUMN].max() < gap:
            raise ValueError("Embargo violated between consecutive partitions")
