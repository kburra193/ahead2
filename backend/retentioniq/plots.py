"""Static evaluation charts. Light surface, validated palette slots 1-3
(blue, orange, aqua), recessive grid, direct labels plus a legend."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import shap  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from .modeling import MODEL_LABELS  # noqa: E402

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
MODEL_COLORS = {"logistic_regression": BLUE, "random_forest": ORANGE, "xgboost": AQUA}
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_orange", [BLUE, "#d9d9d9", ORANGE])
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#eef5fd", BLUE, "#0d3c73"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": TEXT, "axes.labelcolor": TEXT_MUTED, "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT_MUTED, "axes.edgecolor": GRID, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False,
})


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def model_comparison(val_metrics: dict, selected: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    names = list(val_metrics)
    for ax, key, title in zip(axes, ("roc_auc", "pr_auc"),
                              ("ROC-AUC (validation)", "PR-AUC (validation)")):
        values = [val_metrics[n][key] for n in names]
        bars = ax.bar([MODEL_LABELS[n] for n in names], values, width=0.6,
                      color=[MODEL_COLORS[n] for n in names], edgecolor=SURFACE, linewidth=2)
        for bar, n, v in zip(bars, names, values):
            label = f"{v:.3f}" + ("  selected" if n == selected and key == "pr_auc" else "")
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, label,
                    ha="center", va="bottom", color=TEXT, fontsize=9)
        ax.set_title(title)
        ax.set_ylim(0, max(values) * 1.18)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=8.5)
    _save(fig, path)


def _curve_plot(curves: dict, kind: str, prevalence: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for name, (y, p) in curves.items():
        if kind == "roc":
            x_, y_, _ = roc_curve(y, p)
        else:
            y_, x_, _ = precision_recall_curve(y, p)
        ax.plot(x_, y_, color=MODEL_COLORS[name], lw=2, label=MODEL_LABELS[name])
    if kind == "roc":
        ax.plot([0, 1], [0, 1], color=TEXT_MUTED, lw=1, ls="--", label="Chance")
        ax.set(xlabel="False positive rate", ylabel="True positive rate",
               title="ROC curves (validation)")
    else:
        ax.axhline(prevalence, color=TEXT_MUTED, lw=1, ls="--", label="Base rate")
        ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (validation)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right" if kind == "roc" else "upper right")
    _save(fig, path)


def roc_curves(curves: dict, path: Path) -> None:
    _curve_plot(curves, "roc", 0.0, path)


def pr_curves(curves: dict, prevalence: float, path: Path) -> None:
    _curve_plot(curves, "pr", prevalence, path)


def threshold_selection(curve: dict, chosen: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for key, color, label in (("precision", BLUE, "Precision"), ("recall", ORANGE, "Recall"),
                              ("f1", AQUA, "F1")):
        ax.plot(curve["thresholds"], curve[key], color=color, lw=2, label=label)
    ax.axvline(chosen, color=TEXT, lw=1, ls="--")
    ax.text(chosen + 0.01, 0.04, f"selected {chosen:.2f}", color=TEXT, fontsize=9)
    ax.set(xlabel="Decision threshold", ylabel="Score", xlim=(0, 1), ylim=(0, 1.02),
           title="Threshold selection on validation data")
    ax.legend(loc="upper center", ncol=3)
    _save(fig, path)


def confusion_matrix_plot(cm: dict, threshold: float, path: Path) -> None:
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(matrix, cmap=SEQUENTIAL)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            dark = matrix[i, j] > matrix.max() * 0.5
            ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center", fontsize=14,
                    color="#ffffff" if dark else TEXT)
    ax.set_xticks([0, 1], ["Predicted retain", "Predicted churn"])
    ax.set_yticks([0, 1], ["Actual retain", "Actual churn"])
    ax.set_title(f"Test confusion matrix (threshold {threshold:.2f})")
    for spine in ax.spines.values():
        spine.set_visible(False)
    _save(fig, path)


def calibration_plot(tables: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=TEXT_MUTED, lw=1, ls="--", label="Perfect calibration")
    for (label, rows), color in zip(tables.items(), (BLUE, ORANGE)):
        ax.plot([r["mean_predicted"] for r in rows], [r["observed_rate"] for r in rows],
                color=color, lw=2, marker="o", ms=5, mfc=SURFACE, mew=2, label=label)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed churn rate",
           title="Calibration (deciles)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left")
    _save(fig, path)


def shap_importance(mean_abs: dict, units: str, path: Path, top: int = 14) -> None:
    items = sorted(mean_abs.items(), key=lambda kv: kv[1])[-top:]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.barh([k for k, _ in items], [v for _, v in items], color=BLUE, height=0.65,
            edgecolor=SURFACE, linewidth=1)
    for y, (_, v) in enumerate(items):
        ax.text(v, y, f" {v:.2f}", va="center", color=TEXT, fontsize=8.5)
    ax.set(xlabel=f"Mean |SHAP| ({units})", title="Global feature importance (test)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(v for _, v in items) * 1.15)
    _save(fig, path)


def shap_beeswarm(contributions, values, path: Path) -> None:
    numeric = [c for c in values.columns if c in contributions.columns]
    plt.figure(figsize=(7, 4.8))
    shap.summary_plot(contributions[numeric].to_numpy(), values[numeric],
                      cmap=DIVERGING, show=False, max_display=len(numeric))
    ax = plt.gca()
    ax.set_title("SHAP direction: right = raises churn risk", loc="left", fontsize=12,
                 fontweight="bold")
    _save(plt.gcf(), path)


def risk_distribution(probability, high: float, medium: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.hist(probability, bins=40, range=(0, 1), color=BLUE, edgecolor=SURFACE, linewidth=1)
    for x, label in ((medium, f"Medium {medium:.2f}"), (high, f"High {high:.2f}")):
        ax.axvline(x, color=TEXT, lw=1, ls="--")
        ax.text(x + 0.01, ax.get_ylim()[1] * 0.92, label, fontsize=9, color=TEXT)
    ax.set(xlabel="Churn probability", ylabel="Customers", xlim=(0, 1),
           title="Scoring population by churn probability")
    ax.grid(axis="x", visible=False)
    _save(fig, path)
