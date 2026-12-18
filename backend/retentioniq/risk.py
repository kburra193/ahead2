"""Business rules that turn probabilities into risk levels and exposure."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def risk_level(probability) -> np.ndarray:
    """High >= 0.70, Medium >= 0.30 and < 0.70, Low < 0.30."""
    p = np.asarray(probability, dtype=float)
    return np.select(
        [p >= C.HIGH_RISK_THRESHOLD, p >= C.MEDIUM_RISK_THRESHOLD],
        ["High", "Medium"],
        default="Low",
    )


def expected_arr_at_risk(arr, probability) -> np.ndarray:
    return np.round(np.asarray(arr, dtype=float) * np.asarray(probability, dtype=float), 2)


def top_drivers(contributions: pd.DataFrame, k: int = C.TOP_DRIVER_COUNT,
                min_contribution: float = 0.0) -> pd.DataFrame:
    """Per customer, the k features pushing risk up most. Only contributions
    above `min_contribution` count; unfilled slots read NO_DRIVER."""
    values = contributions.to_numpy()
    names = np.array(contributions.columns)
    order = np.argsort(-values, axis=1)[:, :k]
    out = {}
    for rank in range(k):
        picked = order[:, rank]
        chosen = values[np.arange(len(values)), picked]
        out[f"TopRiskDriver{rank + 1}"] = np.where(chosen > min_contribution, names[picked], C.NO_DRIVER)
    return pd.DataFrame(out, index=contributions.index)
