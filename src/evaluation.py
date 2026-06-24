"""Evaluation utilities: metrics, confusion matrices, comparison plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def compute_metrics(y_true, y_pred, y_proba=None, classes=None) -> dict:
    metrics = {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall":    recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1":        f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if y_proba is not None and classes is not None:
        y_bin = label_binarize(y_true, classes=classes)
        try:
            metrics["AUC"] = roc_auc_score(y_bin, y_proba, average="macro",
                                           multi_class="ovr")
        except ValueError:
            metrics["AUC"] = float("nan")
    else:
        metrics["AUC"] = float("nan")
    return metrics


def plot_confusion(cm: np.ndarray, model_name: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                cbar=False, ax=ax,
                xticklabels=range(10), yticklabels=range(10))
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_metric_comparison(df: pd.DataFrame, out_path: Path) -> None:
    metric_cols = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
    plot_df = df.set_index("Model")[metric_cols]
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_df.plot(kind="bar", ax=ax, rot=0, width=0.85, edgecolor="black")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Classifier performance comparison on MNIST (HOG features)")
    ax.legend(loc="lower right", ncol=5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_sample_grid(images: np.ndarray, labels: np.ndarray,
                     out_path: Path, n: int = 25) -> None:
    fig, axes = plt.subplots(5, 5, figsize=(6, 6))
    for ax, img, lbl in zip(axes.flat, images[:n], labels[:n]):
        ax.imshow(img, cmap="gray")
        ax.set_title(str(int(lbl)), fontsize=9)
        ax.axis("off")
    fig.suptitle("Sample MNIST digits", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def cm_from(y_true, y_pred) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(10)))
