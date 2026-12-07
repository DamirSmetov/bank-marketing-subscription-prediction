"""Select a finalist on validation and evaluate it on the held-out test."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    precision_recall_curve,
)
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT, load_config
from src.modeling.evaluation import (
    PROTOCOL,
    REPORT_PATH,
    append_experiment_results,
    append_modeling_findings,
    evaluate_binary,
    experiment_context_id,
)
from src.modeling.models import build_model_pipeline, make_initial_models
from src.modeling.split import DatasetPartition, load_modeling_split
from src.modeling.tuning import RESULTS_PATH as TUNING_RESULTS_PATH
from src.modeling.tuning import RESULTS_SUBDIR, USE_MACRO


REPORTS = PROJECT_ROOT / "reports"
MODEL_PATH = PROJECT_ROOT / "models" / RESULTS_SUBDIR / "final_model.joblib"
FINALISTS_PATH = REPORTS / "experiments" / RESULTS_SUBDIR / "finalists_validation.csv"
TABLES = REPORTS / "tables" / RESULTS_SUBDIR
PREDICTIONS_PATH = TABLES / "final_test_predictions.csv"
METRICS_PATH = TABLES / "final_test_metrics.csv"
CLASSIFICATION_PATH = TABLES / "final_classification_report.csv"
CONFUSION_PATH = REPORTS / "figures" / RESULTS_SUBDIR / "confusion_matrix.png"
CALL_CAPACITY = 200


@dataclass(frozen=True)
class Candidate:
    """Describe a previously tested model configuration."""

    name: str
    model: str
    params: dict[str, Any] = field(default_factory=dict)
    tuning_run_id: str = ""


def _load_candidates(context_id: str) -> list[Candidate]:
    """Load the tuned configurations and retain all five initial candidates."""
    if not TUNING_RESULTS_PATH.exists():
        raise FileNotFoundError("Run python -m src.modeling.tuning first.")

    history = pd.read_csv(
        TUNING_RESULTS_PATH,
        dtype={"context_id": str, "run_id": str, "use_macro": str},
    )
    compatible = history.loc[
        history["context_id"].eq(context_id)
        & history["protocol"].eq(PROTOCOL)
        & history["use_macro"].str.lower().eq(str(USE_MACRO).lower())
    ]
    if compatible.empty:
        raise ValueError("No tuning run matches the current data and settings.")

    run_id = compatible["run_id"].iloc[-1]
    latest = compatible.loc[compatible["run_id"].eq(run_id)]
    expected = set(load_config("tuning/initial_candidates.yaml")["models"])
    if len(latest) != len(expected) or set(latest["model"]) != expected:
        raise ValueError("The latest tuning run is incomplete. Rerun tuning.")

    candidates = [
        Candidate(name=f"{name} / initial", model=name)
        for name in make_initial_models()
    ]
    candidates.extend(
        Candidate(
            name=f"{row.model} / tuned",
            model=row.model,
            params=json.loads(row.best_params_json),
            tuning_run_id=run_id,
        )
        for row in latest.itertuples(index=False)
    )
    return candidates


def _positive_scores(
    model: Pipeline, X: pd.DataFrame
) -> NDArray[np.float64]:
    """Return scores for class 1 in input row order."""
    positive_index = model.classes_.tolist().index(1)
    return np.asarray(model.predict_proba(X)[:, positive_index], dtype=float)


def top_k_metrics(
    predictions: pd.DataFrame, k: int = CALL_CAPACITY
) -> dict[str, float | int]:
    """Measure ranking performance using row order to break score ties."""
    if not 0 < k <= len(predictions):
        raise ValueError("Call capacity must be within the evaluation pool size.")

    ranked = predictions.sort_values(
        ["score", "row_id"], ascending=[False, True]
    )
    observed = int(ranked.head(k)["actual"].sum())
    total_positives = int(predictions["actual"].sum())
    if total_positives == 0:
        raise ValueError("Top-k evaluation requires at least one positive label.")

    prevalence = total_positives / len(predictions)
    precision = observed / k
    return {
        "k": k,
        "top_k_observed_positives": observed,
        "precision_at_k": precision,
        "recall_at_k": observed / total_positives,
        "lift_at_k": precision / prevalence,
        "random_expected_positives_at_k": k * prevalence,
    }


def _prediction_frame(
    partition: DatasetPartition, scores: NDArray[np.float64]
) -> pd.DataFrame:
    """Align scores with the original row IDs, periods, and labels."""
    return pd.DataFrame({
        "row_id": partition.X.index.to_numpy(),
        "period": partition.period.astype(str).to_numpy(),
        "actual": partition.y.to_numpy(),
        "score": scores,
    })


def _select_threshold(
    y: pd.Series, scores: NDArray[np.float64]
) -> float:
    """Choose the highest validation threshold among the F1 maximizers."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    precision = precision[:-1]
    recall = recall[:-1]
    total = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        total,
        out=np.zeros_like(total),
        where=total > 0,
    )
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[best])


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    """Write a CSV through a temporary file and preserve existing results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    try:
        frame.to_csv(temporary, index=False, encoding="utf-8")
        if path.exists():
            if path.read_bytes() != temporary.read_bytes():
                raise FileExistsError(f"Existing results differ: {path}")
            return
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def select_final_model() -> None:
    """Compare finalists on validation and save the fitted winner."""
    if PREDICTIONS_PATH.exists() or METRICS_PATH.exists():
        raise FileExistsError("Test results already exist for this project.")
    if MODEL_PATH.exists():
        raise FileExistsError(f"A model is already frozen at {MODEL_PATH}.")

    split = load_modeling_split()
    context_id = experiment_context_id()
    run_id = uuid4().hex
    rows = []
    winner: tuple[float, float, Candidate, Pipeline, NDArray[np.float64]] | None = None

    for candidate in _load_candidates(context_id):
        pipeline = build_model_pipeline(candidate.model, use_macro=USE_MACRO)
        pipeline.set_params(**candidate.params)
        pipeline.fit(split.train.X, split.train.y)

        scores = _positive_scores(pipeline, split.validation.X)
        predictions = _prediction_frame(split.validation, scores)
        metrics = evaluate_binary(split.validation.y, scores)
        ranking = top_k_metrics(predictions)
        ap = float(metrics["average_precision"])
        precision_at_200 = float(ranking["precision_at_k"])

        rows.append({
            "selection_id": run_id,
            "context_id": context_id,
            "protocol": PROTOCOL,
            "candidate": candidate.name,
            "model": candidate.model,
            "use_macro": USE_MACRO,
            "tuning_run_id": candidate.tuning_run_id,
            "params_json": json.dumps(candidate.params, sort_keys=True),
            "validation_rows": len(predictions),
            "validation_positive_rate": float(split.validation.y.mean()),
            "average_precision": ap,
            "roc_auc": metrics["roc_auc"],
            **ranking,
        })

        rank = (ap, precision_at_200)
        if winner is None or rank > winner[:2]:
            winner = (ap, precision_at_200, candidate, pipeline, scores)

    if winner is None:
        raise RuntimeError("No eligible final model was evaluated.")

    ap, precision_at_200, candidate, model, scores = winner
    threshold = _select_threshold(split.validation.y, scores)
    validation_metrics = evaluate_binary(
        split.validation.y, scores, threshold=threshold
    )
    results = pd.DataFrame(rows).sort_values(
        ["average_precision", "precision_at_k"], ascending=False, kind="stable"
    )
    results["selected"] = results["candidate"].eq(candidate.name)
    append_experiment_results(FINALISTS_PATH, results)

    artifact = {
        "model": model,
        "selection_id": run_id,
        "context_id": context_id,
        "candidate": candidate.name,
        "classifier": candidate.model,
        "use_macro": USE_MACRO,
        "protocol": PROTOCOL,
        "params": candidate.params,
        "threshold": threshold,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = MODEL_PATH.with_suffix(".joblib.tmp")
    try:
        joblib.dump(artifact, temporary, compress=3)
        temporary.replace(MODEL_PATH)
    finally:
        temporary.unlink(missing_ok=True)

    append_modeling_findings(
        f"## Final model selection\n\n"
        f"Selection ID: `{run_id}`.\n\n"
        f"Selected **{candidate.name}** by validation Average Precision "
        f"(macroeconomic features: `{USE_MACRO}`). "
        f"Precision@{CALL_CAPACITY} breaks exact AP ties.\n\n"
        f"Validation AP: **{ap:.4f}**. "
        f"Precision@{CALL_CAPACITY}: **{precision_at_200:.4f}**. "
        f"The threshold selected by validation F1 was **{threshold:.8f}** "
        f"(validation F1 {validation_metrics['f1']:.4f})."
    )

    columns = [
        "candidate", "average_precision", "precision_at_k", "selected",
    ]
    print(results[columns].to_string(index=False, float_format="{:.4f}".format))
    print(f"\nFrozen model: {MODEL_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Validation threshold: {threshold:.8f}")


def _load_or_score_test(
    artifact: dict[str, Any], test: DatasetPartition
) -> pd.DataFrame:
    """Reuse predictions for this selection or score the test once."""
    if PREDICTIONS_PATH.exists():
        predictions = pd.read_csv(
            PREDICTIONS_PATH,
            dtype={"selection_id": str},
            float_precision="round_trip",
        )
        aligned = (
            len(predictions) == len(test.X)
            and predictions["selection_id"].eq(artifact["selection_id"]).all()
            and np.array_equal(predictions["row_id"], test.X.index)
            and np.array_equal(predictions["actual"], test.y)
            and np.array_equal(predictions["period"], test.period.astype(str))
        )
        if not aligned:
            raise ValueError("Saved predictions do not match the frozen selection.")
        return predictions

    if METRICS_PATH.exists():
        raise FileNotFoundError("Test metrics exist but saved predictions are missing.")

    scores = _positive_scores(artifact["model"], test.X)
    predictions = _prediction_frame(test, scores)
    predictions.insert(0, "selection_id", artifact["selection_id"])
    _write_csv(PREDICTIONS_PATH, predictions)
    return predictions


def evaluate_final_test() -> None:
    """Evaluate the frozen selection using its validation threshold."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Run python -m src.modeling.final_evaluation select first."
        )

    artifact = joblib.load(MODEL_PATH)
    if (
        artifact["protocol"] != PROTOCOL
        or artifact["use_macro"] != USE_MACRO
        or artifact["context_id"] != experiment_context_id()
    ):
        raise ValueError("Current data settings differ from the frozen selection.")

    test = load_modeling_split().test
    predictions = _load_or_score_test(artifact, test)
    threshold = artifact["threshold"]
    labels = predictions["actual"]
    scores = predictions["score"]
    predicted = scores.ge(threshold).astype(int)
    metrics = evaluate_binary(labels, scores, threshold=threshold)
    ranking = top_k_metrics(predictions)

    row = {
        "selection_id": artifact["selection_id"],
        "model": artifact["classifier"],
        "use_macro": artifact["use_macro"],
        "protocol": PROTOCOL,
        "test_size": len(test.X),
        "test_positive_rate": float(labels.mean()),
        "validation_threshold": threshold,
        **metrics,
        **ranking,
    }
    _write_csv(METRICS_PATH, pd.DataFrame([row]))

    report = classification_report(
        labels,
        predicted,
        labels=[0, 1],
        target_names=["No subscription", "Subscription"],
        output_dict=True,
        zero_division=0,
    )
    groups = ["No subscription", "Subscription", "macro avg", "weighted avg"]
    report_rows = [
        {"selection_id": artifact["selection_id"], "group": group, **report[group]}
        for group in groups
    ]
    _write_csv(CLASSIFICATION_PATH, pd.DataFrame(report_rows))

    if not CONFUSION_PATH.exists():
        CONFUSION_PATH.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6, 5))
        try:
            ConfusionMatrixDisplay.from_predictions(
                labels,
                predicted,
                labels=[0, 1],
                display_labels=["No subscription", "Subscription"],
                cmap="Blues",
                values_format="d",
                colorbar=False,
                ax=ax,
            )
            ax.set_title(f"Test confusion matrix: {artifact['classifier']}")
            fig.tight_layout()
            fig.savefig(CONFUSION_PATH, dpi=180)
        finally:
            plt.close(fig)

    marker = f"<!-- final-test: {artifact['selection_id']} -->"
    existing = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    if marker not in existing:
        append_modeling_findings(
            f"## Final stratified random test\n\n"
            f"{marker}\n\n"
            f"Model: **{artifact['classifier']}** "
            f"(macroeconomic features: `{artifact['use_macro']}`). "
            f"Test sample: {row['test_size']:,} observations.\n\n"
            f"Average Precision was **{row['average_precision']:.4f}** "
            f"at a test positive rate of **{row['test_positive_rate']:.4f}**. "
            f"ROC-AUC was **{row['roc_auc']:.4f}**.\n\n"
            f"At the frozen validation threshold of **{threshold:.8f}**, "
            f"precision was {row['precision']:.4f}, recall {row['recall']:.4f}, "
            f"F1 {row['f1']:.4f}, and accuracy {row['accuracy']:.4f}.\n\n"
            f"The top {CALL_CAPACITY} contained "
            f"**{row['top_k_observed_positives']} observed subscriptions**. "
            f"Precision@{CALL_CAPACITY} was {row['precision_at_k']:.4f} and "
            f"Lift@{CALL_CAPACITY} was {row['lift_at_k']:.4f}.\n\n"
            "This holdout contains randomly selected contacts from the mixed "
            "historical periods."
        )

    print(f"Test PR-AUC (Average Precision): {row['average_precision']:.4f}")
    print(f"Test Dummy AP reference: {row['test_positive_rate']:.4f}")
    print(f"Test ROC-AUC: {row['roc_auc']:.4f}")
    print(f"Test F1 at the validation threshold: {row['f1']:.4f}")
    print(f"Test Precision@{CALL_CAPACITY}: {row['precision_at_k']:.4f}")


def main() -> None:
    """Run model selection or final test evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "test"))
    args = parser.parse_args()

    if args.stage == "select":
        select_final_model()
    else:
        evaluate_final_test()


if __name__ == "__main__":
    main()
