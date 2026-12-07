"""Tune classifiers with stratified cross-validation on train."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV

from src.config import PROJECT_ROOT, load_config
from src.modeling.evaluation import (
    PROTOCOL,
    append_experiment_results,
    append_modeling_findings,
    evaluate_binary,
    experiment_context_id,
)
from src.modeling.models import THRESHOLD, build_model_pipeline
from src.modeling.split import load_modeling_split


USE_MACRO = load_config("modeling.yaml").get("final_model", {}).get("use_macro", False)
RESULTS_SUBDIR = Path("with_macro") if USE_MACRO else Path()
RESULTS_PATH = PROJECT_ROOT / "reports" / "experiments" / RESULTS_SUBDIR / "tuning_results.csv"


def run_tuning() -> pd.DataFrame:
    """Select hyperparameters by CV AP and score each refit on validation."""
    cfg = load_config("tuning/initial_candidates.yaml")
    context_id = experiment_context_id()
    split = load_modeling_split()
    train, validation = split.train, split.validation
    run_id = uuid4().hex
    rows = []

    for model_name, model_cfg in cfg["models"].items():
        parameter_space = dict(model_cfg["params"])
        if model_name == "XGBoost":
            parameter_space["model__scale_pos_weight"] = model_cfg[
                "scale_pos_weight_candidates"
            ]
        else:
            parameter_space["model__class_weight"] = [None, "balanced"]

        search = RandomizedSearchCV(
            estimator=build_model_pipeline(model_name, use_macro=USE_MACRO),
            param_distributions=parameter_space,
            n_iter=model_cfg["n_iter"],
            scoring="average_precision",
            cv=split.cv_folds,
            refit=True,
            n_jobs=cfg["n_jobs"],
            random_state=cfg["random_state"],
            error_score="raise",
        )
        search.fit(train.X, train.y)
        best = search.best_estimator_
        positive_index = best.classes_.tolist().index(1)
        scores = best.predict_proba(validation.X)[:, positive_index]

        cv_results = search.cv_results_
        best_index = search.best_index_
        fold_ap = [
            float(cv_results[f"split{fold}_test_score"][best_index])
            for fold in range(search.n_splits_)
        ]
        rows.append({
            "run_id": run_id,
            "context_id": context_id,
            "protocol": PROTOCOL,
            "model": model_name,
            "use_macro": USE_MACRO,
            "scoring": search.scoring,
            "n_candidates": len(cv_results["params"]),
            "cv_folds": search.n_splits_,
            "search_random_state": cfg["random_state"],
            "parameter_space_json": json.dumps(parameter_space, sort_keys=True),
            "best_params_json": json.dumps(search.best_params_, sort_keys=True),
            "best_cv_average_precision": float(search.best_score_),
            "best_cv_average_precision_std": float(
                cv_results["std_test_score"][best_index]
            ),
            "best_cv_fold_ap_json": json.dumps(fold_ap),
            "validation_rows": len(validation.y),
            "validation_positive_rate": float(validation.y.mean()),
            "threshold": THRESHOLD,
            **evaluate_binary(validation.y, scores, threshold=THRESHOLD),
        })

    results = pd.DataFrame(rows).sort_values(
        "average_precision", ascending=False, kind="stable"
    ).reset_index(drop=True)
    append_experiment_results(RESULTS_PATH, results)

    lines = [
        "## Hyperparameter tuning",
        "",
        f"Run ID: `{run_id}`. Macroeconomic features: `{USE_MACRO}`.",
        "Hyperparameters were selected by mean Average Precision across stratified "
        "folds within train. The table is ranked by external validation AP.",
        "",
        "| Model | Best CV AP | Validation AP |",
        "|---|---:|---:|",
    ]
    for row in results.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.best_cv_average_precision:.4f} | "
            f"{row.average_precision:.4f} |"
        )
    append_modeling_findings("\n".join(lines))
    return results


def main() -> None:
    """Run the search and print its validation ranking."""
    results = run_tuning()
    columns = ["model", "best_cv_average_precision", "average_precision"]
    print(results[columns].to_string(index=False, float_format="{:.4f}".format))
    print(f"\nMetrics: {RESULTS_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
