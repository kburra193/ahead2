"""Metrics, threshold selection and bootstrap intervals."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, log_loss, precision_recall_curve, precision_score, recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true)
    p = np.asarray(proba, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "prevalence": round(float(y.mean()), 4),
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "log_loss": round(float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12))), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def threshold_curve(y_true, proba) -> dict:
    """Precision, recall and F1 at every candidate threshold."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator,
                   out=np.zeros_like(denominator), where=denominator > 0)
    return {"thresholds": thresholds, "precision": precision, "recall": recall, "f1": f1}


def select_threshold(y_true, proba) -> dict:
    """Choose the F1-maximising threshold. Pass validation data only.

    F1 balances missed churners against wasted outreach when the two errors
    cost roughly the same. If outreach is cheap relative to a lost account,
    prefer a lower threshold (higher recall).
    """
    curve = threshold_curve(y_true, proba)
    best = int(np.argmax(curve["f1"]))
    return {
        "method": "maximize_f1_on_validation",
        "threshold": round(float(curve["thresholds"][best]), 4),
        "validation_f1": round(float(curve["f1"][best]), 4),
        "validation_precision": round(float(curve["precision"][best]), 4),
        "validation_recall": round(float(curve["recall"][best]), 4),
    }


def bootstrap_intervals(y_true, proba, threshold: float, n_boot: int = 500,
                        seed: int = 42, level: float = 0.95) -> dict:
    """Percentile bootstrap intervals for the headline metrics."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    p = np.asarray(proba, dtype=float)
    draws = {"roc_auc": [], "pr_auc": [], "precision": [], "recall": [], "f1": []}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        m = compute_metrics(y[idx], p[idx], threshold)
        for key in draws:
            draws[key].append(m[key])
    low, high = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {k: [round(float(np.percentile(v, low)), 4), round(float(np.percentile(v, high)), 4)]
            for k, v in draws.items()}


def calibration_table(y_true, proba, bins: int = 10) -> list[dict]:
    """Observed churn rate vs mean predicted probability per equal-count bin."""
    y = np.asarray(y_true)
    p = np.asarray(proba, dtype=float)
    order = np.argsort(p)
    rows = []
    for chunk in np.array_split(order, bins):
        rows.append({"mean_predicted": round(float(p[chunk].mean()), 4),
                     "observed_rate": round(float(y[chunk].mean()), 4),
                     "n": int(len(chunk))})
    return rows
