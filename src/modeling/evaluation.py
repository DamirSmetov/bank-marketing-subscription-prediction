"""Shared metrics for binary classification experiments."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_binary(
    y_true: ArrayLike,
    positive_scores: ArrayLike,
    *,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Evaluate positive-class scores and predictions at a fixed threshold."""
    labels = np.asarray(y_true)
    scores = np.asarray(positive_scores, dtype=float)

    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("Labels and scores must be matching one-dimensional arrays.")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Evaluation requires both classes, encoded as 0 and 1.")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Positive-class scores must be finite and between 0 and 1.")
    if not 0 <= threshold <= 1:
        raise ValueError("The threshold must be between 0 and 1.")

    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()

    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }