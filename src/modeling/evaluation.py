"""Shared metrics for binary classification experiments."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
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


from src.config import PROJECT_ROOT, load_config


PROTOCOL = "stratified_random"
REPORT_PATH = PROJECT_ROOT / "reports" / "findings" / "modeling_results.md"


def experiment_context_id() -> str:
    """Identify matching dataset, split, preprocessing, and tuning settings."""
    configs = (
        "data.yaml",
        "modeling.yaml",
        "preprocessing.yaml",
        "tuning/initial_candidates.yaml",
    )
    settings = {"protocol": PROTOCOL, **{name: load_config(name) for name in configs}}
    return sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def append_experiment_results(path: Path, results: pd.DataFrame) -> None:
    """Append completed experiment rows after checking the CSV schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    has_content = path.exists() and path.stat().st_size > 0
    if has_content and not pd.read_csv(path, nrows=0).columns.equals(results.columns):
        raise ValueError(f"Unexpected CSV columns in {path}.")

    results.to_csv(
        path,
        mode="a",
        header=not has_content,
        index=False,
        encoding="utf-8",
    )


def append_modeling_findings(section: str) -> None:
    """Append a section to the modeling report."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    has_content = REPORT_PATH.exists() and REPORT_PATH.stat().st_size > 0
    prefix = "\n\n" if has_content else "# Modeling results\n\n"
    with REPORT_PATH.open("a", encoding="utf-8") as file:
        file.write(prefix + section.rstrip() + "\n")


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
