"""Evaluate and report a prior-based baseline on chronological validation data."""

from __future__ import annotations

import csv
import json
from hashlib import sha256
from pathlib import Path

from sklearn.dummy import DummyClassifier

from src.config import PROJECT_ROOT, load_config
from src.modeling.evaluation import evaluate_binary
from src.modeling.split import load_modeling_split


CSV_PATH = PROJECT_ROOT / "reports" / "tables" / "baseline_metrics.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "findings" / "modeling_results.md"
THRESHOLD = 0.5

ResultRow = dict[str, str | int | float]


def _save_metrics(path: Path, row: ResultRow) -> None:
    """Append a new baseline run while preserving existing CSV rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row)
    has_content = path.exists() and path.stat().st_size > 0

    if has_content:
        with path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != fieldnames:
                raise ValueError(f"Unexpected CSV columns in {path}.")
            if any(existing["run_id"] == row["run_id"] for existing in reader):
                return

    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not has_content:
            writer.writeheader()
        writer.writerow(row)


def _save_findings(path: Path, row: ResultRow) -> None:
    """Append a Markdown section once per baseline run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = f"<!-- baseline-run: {row['run_id']} -->"
    existing = path.read_text(encoding="utf-8") if path.exists() else ""

    if marker in existing:
        return

    heading = "# Modeling results\n\n" if not existing else "\n\n"
    section = f"""## DummyClassifier baseline

{marker}

`DummyClassifier(strategy="prior")` was fitted on {row['train_rows']:,}
training rows ({row['train_start']} through {row['train_end']}) and evaluated on
{row['validation_rows']:,} validation rows
({row['validation_start']} through {row['validation_end']}).

The classifier assigned a constant positive-class score of
**{row['train_positive_rate']:.4f}**, equal to the training positive rate.
Validation ROC-AUC was **{row['roc_auc']:.4f}** and Average Precision was
**{row['average_precision']:.4f}**. The validation positive rate was
**{row['validation_positive_rate']:.4f}**, which is the Average Precision
reference for a constant score.

At threshold **{row['threshold']:.2f}**, precision was
**{row['precision']:.4f}**, recall was **{row['recall']:.4f}**, F1 was
**{row['f1']:.4f}**, and accuracy was **{row['accuracy']:.4f}**.

| Actual class | Predicted negative | Predicted positive |
|---|---:|---:|
| Negative | {row['true_negatives']:,} | {row['false_positives']:,} |
| Positive | {row['false_negatives']:,} | {row['true_positives']:,} |

All validation rows received the same score, so this baseline provides
no ranking among contacts.
"""
    with path.open("a", encoding="utf-8") as file:
        file.write(heading + section)


def run_baseline() -> ResultRow:
    """Fit the dummy model, evaluate validation, and save both artifacts."""
    split = load_modeling_split()
    train = split.train
    validation = split.validation

    model = DummyClassifier(strategy="prior")
    model.fit(train.X, train.y)
    positive_class_index = model.classes_.tolist().index(1)
    positive_scores = model.predict_proba(validation.X)[:, positive_class_index]

    metrics = evaluate_binary(validation.y, positive_scores, threshold=THRESHOLD)
    result: ResultRow = {
        "model": "DummyClassifier",
        "strategy": "prior",
        "dataset_sha256": load_config("modeling.yaml")["split"]["raw_sha256"].lower(),
        "train_start": str(train.period.iloc[0]),
        "train_end": str(train.period.iloc[-1]),
        "train_rows": len(train.y),
        "train_positive_rate": float(train.y.mean()),
        "validation_start": str(validation.period.iloc[0]),
        "validation_end": str(validation.period.iloc[-1]),
        "validation_rows": len(validation.y),
        "validation_positive_rate": float(validation.y.mean()),
        "threshold": THRESHOLD,
        **metrics,
    }

    fingerprint = json.dumps(result, sort_keys=True).encode("utf-8")
    run_id = sha256(fingerprint).hexdigest()[:16]
    row: ResultRow = {"run_id": run_id, **result}

    _save_metrics(CSV_PATH, row)
    _save_findings(REPORT_PATH, row)
    return row


def main() -> None:
    """Run the baseline and print a compact validation summary."""
    row = run_baseline()
    print(f"Baseline run: {row['run_id']}")
    print(f"Validation ROC-AUC: {row['roc_auc']:.4f}")
    print(f"Validation Average Precision: {row['average_precision']:.4f}")
    print(f"Metrics: {CSV_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Findings: {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()