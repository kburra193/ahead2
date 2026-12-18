"""Score data/raw/churn_scoring.csv with the saved model.

Usage: python scripts/score_customers.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from retentioniq import config as C, data, plots  # noqa: E402
from retentioniq.predictor import ChurnPredictor  # noqa: E402


def main() -> None:
    predictor = ChurnPredictor.load()
    scoring = data.load_scoring()
    predictions = predictor.score(scoring)
    C.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(C.PREDICTIONS_PATH, index=False, lineterminator="\n")
    plots.risk_distribution(predictions["ChurnProbability"], C.HIGH_RISK_THRESHOLD,
                            C.MEDIUM_RISK_THRESHOLD, C.CHARTS_DIR / "risk_distribution.png")

    print(f"Model {predictor.model_version}; threshold {predictor.threshold}")
    print(f"Wrote {len(predictions):,} rows to {C.PREDICTIONS_PATH}")
    summary = predictions.groupby("RiskLevel").agg(
        customers=("CustomerID", "size"),
        arr=("AnnualRecurringRevenue", "sum"),
        expected_arr_at_risk=("ExpectedARRAtRisk", "sum"),
    ).reindex(["High", "Medium", "Low"])
    print(summary.round(0).to_string())
    print(f"Predicted churners: {int(predictions['PredictedChurn'].sum()):,}; "
          f"total expected ARR at risk: {predictions['ExpectedARRAtRisk'].sum():,.0f}")


if __name__ == "__main__":
    main()
