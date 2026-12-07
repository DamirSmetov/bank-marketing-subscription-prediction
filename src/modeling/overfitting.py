"""Compare training and validation AP for the saved final model."""

import pandas as pd

from src.modeling.evaluation import evaluate_binary
from src.modeling.final_evaluation import _positive_scores
from src.modeling.post_evaluation import EXPERIMENTS, FINDINGS, load_final_run, write_csv, write_report


def main() -> None:
    """Report the generalization gap without using test labels as a metric."""
    run = load_final_run()
    rows = []
    for name, partition in (("train", run.split.train), ("validation", run.split.validation)):
        scores = _positive_scores(run.model, partition.X)
        rows.append({
            "selection_id": run.selection_id,
            "candidate": run.candidate,
            "partition": name,
            "rows": len(partition.y),
            "positive_rate": float(partition.y.mean()),
            **evaluate_binary(partition.y, scores, threshold=run.threshold),
        })

    results = pd.DataFrame(rows)
    train_ap, validation_ap = results["average_precision"]
    gap = train_ap - validation_ap
    write_csv(EXPERIMENTS / run.selection_id / "overfitting.csv", results)
    write_report(
        FINDINGS / run.selection_id / "overfitting.md",
        f"# Overfitting check\n\n"
        f"Model: {run.candidate}. Selection ID: {run.selection_id}.\n\n"
        f"| Train AP | Validation AP | Train minus validation AP |\n"
        f"|---:|---:|---:|\n"
        f"| {train_ap:.4f} | {validation_ap:.4f} | {gap:+.4f} |\n\n"
        "The training score is in-sample. The validation score is out-of-sample "
        "and was used for model selection. A positive gap measures how much AP "
        "drops outside the fitting sample under this stratified split. These "
        "values do not establish performance on later campaigns.\n",
    )
    print(f"Train AP: {train_ap:.4f}; validation AP: {validation_ap:.4f}; gap: {gap:+.4f}")


if __name__ == "__main__":
    main()
