# RetentionIQ

Enterprise customer churn prediction and multi-agent customer retention
platform.

**Status:** Phase 1 (data foundation) and Phase 2A (local ML pipeline) are done.
All data and policies are synthetic.

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux use `python3.12 -m venv .venv` and `.venv/bin/python`.

## Run the pipeline

```powershell
.\.venv\Scripts\python.exe scripts\generate_data.py    # Phase 1: data/raw/*.csv
.\.venv\Scripts\python.exe scripts\train_model.py      # Phase 2A: train, select, explain, save
.\.venv\Scripts\python.exe scripts\score_customers.py  # data/predictions/churn_predictions.csv
.\.venv\Scripts\python.exe -m pytest -q                # all tests (run after the three steps)
```

The default seed is 42. The same seed and pinned versions give identical data.
Training takes about 35 seconds.

## Machine learning (Phase 2A)

Qlik Predict was unavailable, so churn modelling runs locally.

- **Splits:** chronological by `ObservationDate` (60/20/20 of the usable date
  range) with a 90-day embargo between partitions, so no label window overlaps a
  later partition.
- **Models:** Logistic Regression, Random Forest and XGBoost share one
  preprocessing pipeline. The best validation PR-AUC wins.
- **Threshold:** the F1-maximising value on validation data only. The test
  partition is used once, for the selected model.
- **Explanations:** SHAP, summed back to the 14 business features, with
  automated checks of additivity and direction.
- **Risk levels:** High >= 0.70, Medium >= 0.30, Low < 0.30.
- **Results and charts:** see the generated [model card](docs/model_card.md) and
  `models/metrics_report.json`.

Reuse for a future API:

```python
from retentioniq.predictor import ChurnPredictor   # add backend/ to the path
predictor = ChurnPredictor.load()
scored = predictor.score(customers_df)              # input columns + 9 prediction columns
```

Model binaries (`models/*.joblib`) and the predictions CSV are git-ignored.
Rebuild them with the commands above.

## Layout

| Path | Contents |
|---|---|
| `scripts/generate_data.py` | Data generation pipeline and distribution report |
| `scripts/train_model.py`, `scripts/score_customers.py` | Training and scoring entry points |
| `backend/retentioniq/` | Reusable ML package (data, preprocessing, models, evaluation, SHAP, predictor) |
| `data/raw/` | `churn_training.csv` (10,000), `churn_scoring.csv` (2,000) |
| `data/predictions/` | `churn_predictions.csv` (2,000 scored customers) |
| `models/` | Threshold, feature schema, metadata and metrics JSON (+ ignored binaries) |
| `knowledge/` | Five synthetic policy documents |
| `tests/` | Data, policy, ML unit and output validation (45 tests) |
| `docs/` | [Data dictionary](docs/data_dictionary.md), [model card](docs/model_card.md), `charts/` |
| `frontend/`, `qlik/` | Empty, reserved for later phases |

## Modelling notes

- `CustomerID` and `ObservationDate` are never model features.
- The data is simulated, so model metrics say nothing about real-world accuracy.
