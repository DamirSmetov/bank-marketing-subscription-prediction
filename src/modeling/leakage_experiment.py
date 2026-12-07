"""Measure post-call duration leakage in an isolated validation experiment."""

import pandas as pd
from sklearn.base import clone

from src.config import load_config
from src.data.load import load_raw
from src.modeling.evaluation import evaluate_binary
from src.modeling.final_evaluation import _positive_scores, _select_threshold
from src.modeling.post_evaluation import EXPERIMENTS, FINDINGS, load_final_run, write_csv, write_report
from src.preprocessing.pipeline import build_preprocessor


def main() -> None:
    """Fit the same configuration with and without duration on the original train."""
    run = load_final_run()
    train, validation = run.split.train, run.split.validation
    if "duration" in train.X or "duration" in validation.X:
        raise ValueError("The primary split already contains the post-call feature.")

    durations = load_raw()["duration"]
    preprocessing_cfg = load_config("preprocessing.yaml")
    preprocessing_cfg["features"]["use_macro"] = run.use_macro
    data_cfg = load_config("data.yaml")
    data_cfg["leakage_columns"] = [
        name for name in data_cfg["leakage_columns"] if name != "duration"
    ]

    rows = []
    for include_duration in (False, True):
        pipeline = clone(run.model)
        X_train, X_val = train.X, validation.X
        if include_duration:
            X_train = X_train.assign(duration=durations.loc[X_train.index])
            X_val = X_val.assign(duration=durations.loc[X_val.index])
            pipeline.set_params(preprocessor=build_preprocessor(preprocessing_cfg, data_cfg))

        pipeline.fit(X_train, train.y)
        transformed = pipeline.named_steps["preprocessor"].transform(X_train.iloc[:1])
        if not preprocessing_cfg["pca"]["enabled"] and (
            ("duration" in transformed.columns) != include_duration
        ):
            raise ValueError("The transformed features do not match the leakage variant.")
        scores = _positive_scores(pipeline, X_val)
        threshold = _select_threshold(validation.y, scores)
        rows.append({
            "selection_id": run.selection_id,
            "candidate": run.candidate,
            "dataset": "validation",
            "include_duration": include_duration,
            "validation_rows": len(validation.y),
            "positive_rate": float(validation.y.mean()),
            "validation_f1_threshold": threshold,
            **evaluate_binary(validation.y, scores, threshold=threshold),
        })

    results = pd.DataFrame(rows)
    without, with_duration = rows
    delta = with_duration["average_precision"] - without["average_precision"]
    write_csv(EXPERIMENTS / run.selection_id / "duration_leakage.csv", results)
    write_report(
        FINDINGS / run.selection_id / "duration_leakage.md",
        f"# Duration leakage experiment\n\n"
        f"Model configuration: {run.candidate}. Selection ID: {run.selection_id}.\n\n"
        "Both variants used the original train and validation identities and the "
        "same estimator parameters. The only input difference is call duration. "
        "F1 uses a threshold selected separately for each variant on validation.\n\n"
        "| Features | Validation AP | Validation ROC-AUC | Validation F1 |\n"
        "|---|---:|---:|---:|\n"
        f"| Pre-call feature set | {without['average_precision']:.4f} | "
        f"{without['roc_auc']:.4f} | {without['f1']:.4f} |\n"
        f"| Pre-call feature set plus duration | {with_duration['average_precision']:.4f} | "
        f"{with_duration['roc_auc']:.4f} | {with_duration['f1']:.4f} |\n\n"
        f"AP change with duration: **{delta:+.4f}**. Duration is recorded after the "
        "call, so it leaks information unavailable when choosing whom to call. "
        "This benchmark uses validation and preserves the saved primary model and test results.\n",
    )
    print(f"Validation AP change with duration: {delta:+.4f}")


if __name__ == "__main__":
    main()
