"""Train, compare, select and persist the churn model (Phase 2A).

Usage: python scripts/train_model.py
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import sklearn  # noqa: E402
import xgboost  # noqa: E402
from sklearn.base import clone  # noqa: E402

from retentioniq import artifacts, config as C, evaluation as ev, plots  # noqa: E402
from retentioniq import data, explain, modeling, reporting  # noqa: E402
from retentioniq.preprocessing import select_features  # noqa: E402


def main() -> None:
    started = time.time()
    df = data.load_training()
    splits = data.chronological_split(df)
    print("Splits:")
    for name, info in splits.summary().items():
        print(f"  {name}: {info}")

    X = {n: select_features(getattr(splits, n)) for n in ("train", "validation", "test")}
    y = {n: getattr(splits, n)[C.TARGET_COLUMN].to_numpy() for n in X}

    # 1. Fit every candidate on train, evaluate on validation only.
    fitted, val_proba, val_metrics, val_tuned, val_thresholds = {}, {}, {}, {}, {}
    for name, estimator in modeling.candidate_estimators().items():
        pipeline = modeling.build_pipeline(clone(estimator)).fit(X["train"], y["train"])
        proba = pipeline.predict_proba(X["validation"])[:, 1]
        choice = ev.select_threshold(y["validation"], proba)
        fitted[name], val_proba[name] = pipeline, proba
        val_thresholds[name] = choice
        val_metrics[name] = ev.compute_metrics(y["validation"], proba, 0.5)
        val_tuned[name] = ev.compute_metrics(y["validation"], proba, choice["threshold"])
        print(f"  {name:20s} val ROC-AUC {val_metrics[name]['roc_auc']:.4f} "
              f"PR-AUC {val_metrics[name]['pr_auc']:.4f} "
              f"F1@{choice['threshold']:.2f} {val_tuned[name]['f1']:.4f}")

    # 2. Select by validation PR-AUC (threshold-free, suited to 19% prevalence);
    #    ROC-AUC breaks ties.
    selected = max(val_metrics, key=lambda n: (val_metrics[n]["pr_auc"], val_metrics[n]["roc_auc"]))
    threshold_info = val_thresholds[selected]
    threshold = threshold_info["threshold"]
    pipeline = fitted[selected]
    print(f"Selected: {selected}; threshold {threshold} (validation only)")

    # 3. One-time evaluation of the selected model on untouched test data.
    test_proba = pipeline.predict_proba(X["test"])[:, 1]
    test_metrics = ev.compute_metrics(y["test"], test_proba, threshold)
    test_ci = ev.bootstrap_intervals(y["test"], test_proba, threshold)
    print(f"Test: {test_metrics}")

    # 4. SHAP.
    background = explain.background_sample(pipeline, X["train"])
    explainer = explain.ChurnExplainer(pipeline, background)
    shap_sample = splits.test
    verification = explain.verify_explanations(explainer, shap_sample)
    contribs = explainer.contributions(shap_sample)
    print(f"SHAP checks passed: {verification['all_checks_passed']} "
          f"(additivity error {verification['max_additivity_error']})")

    # 5. Charts.
    ch = C.CHARTS_DIR
    plots.model_comparison(val_metrics, selected, ch / "model_comparison.png")
    plots.roc_curves({n: (y["validation"], p) for n, p in val_proba.items()}, ch / "roc_curves.png")
    plots.pr_curves({n: (y["validation"], p) for n, p in val_proba.items()},
                    float(y["validation"].mean()), ch / "pr_curves.png")
    plots.threshold_selection(ev.threshold_curve(y["validation"], val_proba[selected]),
                              threshold, ch / "threshold_selection.png")
    plots.confusion_matrix_plot(test_metrics["confusion_matrix"], threshold,
                                ch / "confusion_matrix_test.png")
    calibration = {"Validation": ev.calibration_table(y["validation"], val_proba[selected]),
                   "Test": ev.calibration_table(y["test"], test_proba)}
    plots.calibration_plot(calibration, ch / "calibration.png")
    plots.shap_importance(verification["mean_abs_shap"], verification["shap_units"],
                          ch / "shap_importance.png")
    plots.shap_beeswarm(contribs, shap_sample[C.NUMERIC_FEATURES], ch / "shap_beeswarm.png")

    # 6. Persist artifacts, metrics report and model card.
    data_hash = data.file_sha256(C.TRAINING_PATH)
    version = f"churn-{selected.replace('_', '-')}-v{C.MODEL_SERIES_VERSION}-{data_hash[:8]}"
    metadata = {
        "model_version": version,
        "model_name": selected,
        "model_label": modeling.MODEL_LABELS[selected],
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "training_data_sha256": data_hash,
        "training_rows": int(len(splits.train)),
        "target": f"{C.TARGET_COLUMN}: churn within {C.LABEL_WINDOW_DAYS} days of ObservationDate",
        "selection_metric": "validation PR-AUC (ROC-AUC tie-break)",
        "threshold_file": artifacts.THRESHOLD_FILE,
        "risk_bands": {"high": C.HIGH_RISK_THRESHOLD, "medium": C.MEDIUM_RISK_THRESHOLD},
        "random_state": C.RANDOM_STATE,
        "libraries": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                      "xgboost": xgboost.__version__, "shap": shap.__version__,
                      "joblib": joblib.__version__, "pandas": pd.__version__,
                      "numpy": np.__version__},
    }
    artifacts.save_model(pipeline, background,
                         {**threshold_info, "risk_bands": metadata["risk_bands"]},
                         artifacts.build_feature_schema(splits.train), metadata)
    report = {
        "model_version": version,
        "selected_model": selected,
        "splits": splits.summary(),
        "validation_at_0.5": val_metrics,
        "validation_at_tuned_threshold": val_tuned,
        "selected_threshold": threshold_info,
        "test": {"metrics": test_metrics, "bootstrap_95ci": test_ci,
                 "note": "Evaluated once, for the selected model only."},
        "calibration": calibration,
        "shap_verification": verification,
        "charts_dir": str(C.CHARTS_DIR.relative_to(C.ROOT)).replace("\\", "/"),
    }
    artifacts.write_json(C.MODELS_DIR / artifacts.METRICS_FILE, report)
    reporting.write_model_card(report, metadata, C.DOCS_DIR / "model_card.md")
    size = (C.MODELS_DIR / artifacts.PIPELINE_FILE).stat().st_size / 1024
    print(f"Saved artifacts to {C.MODELS_DIR} (pipeline {size:.0f} KB)")
    print(f"Finished in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
