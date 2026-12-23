"""Evaluation: metrics, calibration, confusion matrix and error analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)


def expected_calibration_error(y_true, proba: np.ndarray, classes, bins: int = 10) -> float:
    """Top-label ECE: ``sum_b |B|/n * |acc(B) - conf(B)|`` over confidence bins."""
    y_true = np.asarray(y_true)
    conf = proba.max(axis=1)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def multiclass_brier(y_true, proba: np.ndarray, classes) -> float:
    """Mean over samples of ``sum_k (p_k - 1[y = k])^2``."""
    onehot = (np.asarray(y_true)[:, None] == np.asarray(classes)[None, :]).astype(float)
    return float(((proba - onehot) ** 2).sum(axis=1).mean())


def compute_metrics(y_true, proba: np.ndarray, classes) -> dict:
    y_pred = np.asarray(classes)[proba.argmax(axis=1)]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "log_loss": float(log_loss(y_true, proba, labels=list(classes))),
        "brier": multiclass_brier(y_true, proba, classes),
        "ece": expected_calibration_error(y_true, proba, classes),
        "per_class": classification_report(y_true, y_pred, labels=list(classes), output_dict=True, zero_division=0),
    }


def plot_confusion(y_true, y_pred, labels, path: str | Path, title: str) -> Path:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(1.0 * len(labels) + 2.5, 0.9 * len(labels) + 2))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color="white" if norm[i, j] > 0.6 else "#222222")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row share")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_reliability(y_true, proba: np.ndarray, classes, path: str | Path, title: str, bins: int = 10) -> Path:
    conf = proba.max(axis=1)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    correct = pred == np.asarray(y_true)
    edges = np.linspace(0, 1, bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
            ns.append(m.sum())
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", label="perfect calibration")
    ax.plot(xs, ys, marker="o", color="#0072B2", label="model")
    for x, y, n in zip(xs, ys, ns, strict=True):
        ax.annotate(str(n), (x, y), textcoords="offset points", xytext=(4, -10), fontsize=7, color="#555555")
    ax.set_xlabel("mean predicted confidence (top class)")
    ax.set_ylabel("observed accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def error_analysis(texts, y_true, proba: np.ndarray, classes, k: int = 15) -> dict:
    """Misclassified examples, most-confused pairs and confidence statistics."""
    classes = np.asarray(classes)
    pred = classes[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    df = pd.DataFrame({"texto": list(texts), "true": list(y_true), "pred": pred, "confidence": conf})
    errors = df[df.true != df.pred].sort_values("confidence", ascending=False)
    pairs = errors.groupby(["true", "pred"]).size().sort_values(ascending=False).rename("count").reset_index().head(10)
    return {
        "errors": errors,
        "top_confusions": pairs,
        "confident_errors": errors.head(k),
        "error_rate": float(len(errors) / len(df)) if len(df) else 0.0,
        "mean_conf_correct": float(df.loc[df.true == df.pred, "confidence"].mean()),
        "mean_conf_errors": float(errors.confidence.mean()) if len(errors) else float("nan"),
        "share_low_confidence": float((conf < 0.5).mean()),
        "accuracy_low_confidence": float((df.true == df.pred)[conf < 0.5].mean()) if (conf < 0.5).any() else None,
    }
