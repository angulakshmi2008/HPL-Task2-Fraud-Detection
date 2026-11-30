"""Evaluation metrics and visualization utilities for Task 2: Fraud Detection."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_classifier(
    model, X_test, y_test
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    """Evaluate a fitted binary classifier on an untouched test set."""
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred.astype(float)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_fraud": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall_fraud": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1_fraud": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "confusion_matrix": {
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
            "matrix": cm.tolist(),
        },
        "test_support": {
            "total": int(len(y_test)),
            "legitimate_0": int((y_test == 0).sum()),
            "fraud_1": int((y_test == 1).sum()),
        },
    }
    return metrics, y_prob, cm


def plot_class_distribution(
    y: Sequence[int], output_path: Union[str, Path]
) -> Path:
    """Plot class imbalance counts on a log scale with exact labels."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    y_arr = np.asarray(y)
    counts = [int((y_arr == 0).sum()), int((y_arr == 1).sum())]
    labels = ["Legitimate (Class 0)", "Fraudulent (Class 1)"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, counts, color=["#2b7bba", "#d62728"], width=0.5)
    ax.set_yscale("log")
    ax.set_title("Transaction Class Distribution (Log Scale)")
    ax.set_ylabel("Number of Transactions (log scale)")
    for bar, count in zip(bars, counts):
        pct = count / len(y_arr) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.15,
            f"{count:,}\n({pct:.3f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(top=max(counts) * 3.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_confusion_matrix(
    cm: np.ndarray, output_path: Union[str, Path]
) -> Path:
    """Plot confusion matrix heatmap for test predictions."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted Legit (0)", "Predicted Fraud (1)"],
        yticklabels=["Actual Legit (0)", "Actual Fraud (1)"],
        ax=ax,
    )
    ax.set_title("Test Set Confusion Matrix (Untouched Test Split)")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_roc_and_pr_curves(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    roc_auc: float,
    pr_auc: float,
    output_path: Union[str, Path],
) -> Path:
    """Plot side-by-side ROC Curve and Precision-Recall Curve."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(fpr, tpr, color="#1f77b4", lw=2, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower right")

    axes[1].plot(recall, precision, color="#d62728", lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].set_title("Precision-Recall Curve (Fraud Class = 1)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_feature_importance(
    pipeline,
    feature_names: Sequence[str],
    output_path: Union[str, Path],
    top_n: int = 15,
) -> Path:
    """Plot top-N Random Forest feature importances."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    clf = pipeline.named_steps["classifier"]
    importances = np.asarray(clf.feature_importances_)
    indices = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(
        [feature_names[i] for i in indices],
        importances[indices],
        color="#2ca02c",
    )
    ax.set_title(f"Top {min(top_n, len(feature_names))} Feature Importances (Random Forest)")
    ax.set_xlabel("Gini Importance")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
