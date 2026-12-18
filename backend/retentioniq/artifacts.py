"""Saving and loading model artifacts under models/."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from . import config as C

PIPELINE_FILE = "churn_pipeline.joblib"
BACKGROUND_FILE = "shap_background.joblib"
THRESHOLD_FILE = "threshold.json"
SCHEMA_FILE = "feature_schema.json"
METADATA_FILE = "model_metadata.json"
METRICS_FILE = "metrics_report.json"


def write_json(path: Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_feature_schema(train: pd.DataFrame) -> dict:
    return {
        "numeric": {c: {"min_seen": float(train[c].min()), "max_seen": float(train[c].max()),
                        "allowed_range": list(C.NUMERIC_BOUNDS[c]),
                        "log_transformed": c in C.LOG_FEATURES}
                    for c in C.NUMERIC_FEATURES},
        "categorical": {c: sorted(train[c].unique().tolist()) for c in C.CATEGORICAL_FEATURES},
        "feature_order": C.FEATURES,
        "excluded_columns": C.EXCLUDED_COLUMNS + [C.TARGET_COLUMN],
        "excluded_reason": "Identifiers and raw dates are not generalizable; the target is the label.",
    }


def save_model(pipeline: Pipeline, background: pd.DataFrame, threshold: dict,
               schema: dict, metadata: dict, models_dir: Path = C.MODELS_DIR) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, models_dir / PIPELINE_FILE, compress=3)
    joblib.dump(background, models_dir / BACKGROUND_FILE, compress=3)
    write_json(models_dir / THRESHOLD_FILE, threshold)
    write_json(models_dir / SCHEMA_FILE, schema)
    write_json(models_dir / METADATA_FILE, metadata)


def load_model(models_dir: Path = C.MODELS_DIR) -> dict:
    needed = [PIPELINE_FILE, BACKGROUND_FILE, THRESHOLD_FILE, SCHEMA_FILE, METADATA_FILE]
    absent = [f for f in needed if not (models_dir / f).exists()]
    if absent:
        raise FileNotFoundError(f"Missing in {models_dir}: {absent}. Run scripts/train_model.py")
    return {
        "pipeline": joblib.load(models_dir / PIPELINE_FILE),
        "background": joblib.load(models_dir / BACKGROUND_FILE),
        "threshold": read_json(models_dir / THRESHOLD_FILE),
        "schema": read_json(models_dir / SCHEMA_FILE),
        "metadata": read_json(models_dir / METADATA_FILE),
    }
