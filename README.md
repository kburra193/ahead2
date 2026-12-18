# RetentionIQ

Enterprise customer churn prediction and multi-agent customer retention
platform.

**Status:** Phase 1 (data foundation). All data and policies are synthetic.

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux use `python3.12 -m venv .venv` and `.venv/bin/python`.

## Generate and validate

```powershell
.\.venv\Scripts\python.exe scripts\generate_data.py
.\.venv\Scripts\python.exe -m pytest -q
```

The default seed is 42. The same seed and pinned versions give identical files.

## Layout

| Path | Contents |
|---|---|
| `scripts/generate_data.py` | Data generation pipeline and distribution report |
| `data/raw/` | `churn_training.csv` (10,000), `churn_scoring.csv` (2,000) |
| `data/predictions/` | Model output (later phase) |
| `knowledge/` | Five synthetic policy documents |
| `tests/` | Data and policy validation |
| `docs/` | [Data dictionary](docs/data_dictionary.md) |
| `backend/`, `frontend/`, `qlik/` | Empty, reserved for later phases |

## Modelling notes

- Exclude `CustomerID` from model features. Its number range differs between
  training and scoring.
- Do not use `ObservationDate` as a raw feature. All scoring dates are later
  than all training dates.
- Split validation data by time, not only at random.
- The data is simulated, so model metrics say nothing about real-world accuracy.
