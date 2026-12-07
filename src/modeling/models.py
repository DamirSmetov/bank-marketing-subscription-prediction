"""Compare initial classifiers on a fixed stratified random validation set."""

from __future__ import annotations

import json
import math
from uuid import uuid4

import pandas as pd
import sklearn
import xgboost
from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import PROJECT_ROOT, load_config
from src.modeling.evaluation import (
    PROTOCOL,
    REPORT_PATH,
    append_experiment_results,
    append_modeling_findings,
    evaluate_binary,
    experiment_context_id,
)
from src.modeling.split import load_modeling_split
from src.preprocessing.pipeline import build_preprocessor


RESULTS_PATH = PROJECT_ROOT / "reports" / "experiments" / "initial_models.csv"
RANDOM_STATE = 42
THRESHOLD = 0.5


def make_initial_models() -> dict[str, ClassifierMixin]:
    """Create fresh classifiers with fixed parameters for the comparison."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=50,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            max_leaf_nodes=15,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }


def _model_params_json(model: ClassifierMixin) -> str:
    """Serialize estimator parameters, including XGBoost's NaN sentinel."""
    params = {
        name: "NaN" if isinstance(value, float) and math.isnan(value) else value
        for name, value in model.get_params(deep=False).items()
    }
    return json.dumps(params, sort_keys=True, allow_nan=False)


def build_model_pipeline(model_name: str, *, use_macro: bool) -> Pipeline:
    """Create an unfitted pipeline with the initial model and preprocessing."""
    preprocessing_cfg = load_config("preprocessing.yaml")
    preprocessing_cfg["features"]["use_macro"] = use_macro
    return Pipeline([
        ("preprocessor", build_preprocessor(preprocessing_cfg)),
        ("model", make_initial_models()[model_name]),
    ])


def _save_findings(results: pd.DataFrame) -> None:
    """Append the validation ranking and the paired macro comparison."""
    best = results.iloc[0]

    macro_comparison = results.pivot(
        index="model",
        columns="use_macro",
        values="average_precision",
    )
    macro_comparison = macro_comparison.assign(
        delta=macro_comparison[True] - macro_comparison[False]
    ).sort_values("delta", ascending=False)

    lines = [
        "## Initial classifier comparison",
        "",
        f"Run ID: `{best['run_id']}`",
        "",
        f"Stratified random validation: {best['validation_rows']:,} observations.",
        f"Dummy Average Precision reference: {best['dummy_average_precision']:.4f}.",
        f"Highest validation Average Precision: **{best['average_precision']:.4f}** "
        f"for **{best['model']}** (use_macro={best['use_macro']}).",
        "",
        "| Model | AP without macro | AP with macro | AP change |",
        "|---|---:|---:|---:|",
    ]
    for name, row in macro_comparison.iterrows():
        lines.append(
            f"| {name} | {row[False]:.4f} | {row[True]:.4f} | {row['delta']:+.4f} |"
        )

    lines.extend([
        "",
        "AP changes describe this random validation sample.",
        "",
    ])

    append_modeling_findings("\n".join(lines))


def run_initial_models() -> pd.DataFrame:
    """Fit fixed configurations, evaluate validation, and save the comparison."""
    split = load_modeling_split()
    train = split.train
    validation = split.validation

    split_cfg = load_config("modeling.yaml")["split"]
    context_id = experiment_context_id()
    validation_positive_rate = float(validation.y.mean())
    run_id = uuid4().hex
    rows = []

    for use_macro in (False, True):
        for name in make_initial_models():
            pipeline = build_model_pipeline(name, use_macro=use_macro)
            model_params = _model_params_json(pipeline.named_steps["model"])

            pipeline.fit(train.X, train.y)
            positive_index = pipeline.classes_.tolist().index(1)
            positive_scores = pipeline.predict_proba(validation.X)[:, positive_index]
            metrics = evaluate_binary(
                validation.y,
                positive_scores,
                threshold=THRESHOLD,
            )

            rows.append({
                "run_id": run_id,
                "protocol": PROTOCOL,
                "context_id": context_id,
                "model": name,
                "use_macro": use_macro,
                "dataset_sha256": split_cfg["raw_sha256"].lower(),
                "train_rows": len(train.y),
                "validation_rows": len(validation.y),
                "threshold": THRESHOLD,
                "random_state": RANDOM_STATE,
                "scikit_learn_version": sklearn.__version__,
                "xgboost_version": xgboost.__version__,
                "model_params_json": model_params,
                "dummy_average_precision": validation_positive_rate,
                "average_precision_gain_over_dummy": (
                    metrics["average_precision"] - validation_positive_rate
                ),
                **metrics,
            })

    results = (
        pd.DataFrame(rows)
        .sort_values("average_precision", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    append_experiment_results(RESULTS_PATH, results)
    _save_findings(results)
    return results


def main() -> None:
    """Run the comparison and print its validation ranking."""
    results = run_initial_models()
    columns = [
        "model",
        "use_macro",
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "f1",
    ]
    print("Validation ranking by PR-AUC (Average Precision)")
    print(results[columns].to_string(index=False, float_format="{:.4f}".format))
    print(f"\nMetrics: {RESULTS_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Findings: {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
