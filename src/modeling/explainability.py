"""Explain the frozen final classifier with global and local SHAP values."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from xgboost import DMatrix, XGBClassifier

from src.config import load_config
from src.modeling.models import RANDOM_STATE
from src.modeling.post_evaluation import FIGURES, FINDINGS, load_final_run, write_csv, write_report


def _shap_values(
    estimator: Any, features: pd.DataFrame, train_background: pd.DataFrame | None
) -> shap.Explanation:
    """Explain class 1 in the raw output units of the fitted estimator."""
    if isinstance(estimator, XGBClassifier):
        booster = estimator.get_booster()
        matrix = DMatrix(features, missing=estimator.missing)
        best_iteration = getattr(estimator, "best_iteration", None)
        rounds = (0, best_iteration + 1) if best_iteration is not None else (0, 0)
        contributions = booster.predict(matrix, pred_contribs=True, iteration_range=rounds)
        return shap.Explanation(
            values=contributions[:, :-1],
            base_values=contributions[:, -1],
            data=features.to_numpy(),
            feature_names=features.columns.tolist(),
        )

    if isinstance(estimator, LogisticRegression):
        explainer = shap.LinearExplainer(estimator, train_background)
    else:
        explainer = shap.TreeExplainer(estimator, feature_perturbation="tree_path_dependent")
    explanation = explainer(features)
    if explanation.values.ndim == 3:
        return explanation[:, :, estimator.classes_.tolist().index(1)]
    return explanation


def _save_plot(path: Path, plot: Callable[..., Any], explanation: shap.Explanation) -> None:
    """Save a figure once and close it after rendering."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    plot(explanation, max_display=14, show=False)
    fig = plt.gcf()
    try:
        fig.savefig(path, bbox_inches="tight", dpi=180)
    finally:
        plt.close(fig)


def main() -> None:
    """Save global importance and two local explanations on the frozen test."""
    run = load_final_run()
    preprocessor = run.model.named_steps["preprocessor"]
    estimator = run.model.named_steps["model"]
    X_test = run.split.test.X
    ranked = run.predictions.sort_values(["score", "row_id"], ascending=[False, True])
    local = ranked.drop_duplicates("actual").sort_values("actual")
    sample = X_test.sample(n=min(700, len(X_test)), random_state=RANDOM_STATE)
    X_explain = pd.concat([sample, X_test.loc[local["row_id"].to_numpy()]])
    X_explain = X_explain.loc[~X_explain.index.duplicated()]
    features = preprocessor.transform(X_explain)
    background = None
    if isinstance(estimator, LogisticRegression):
        train = run.split.train.X
        background = preprocessor.transform(train.sample(
            n=min(100, len(train)), random_state=RANDOM_STATE
        ))

    explanation = _shap_values(estimator, features, background)
    sample_positions = X_explain.index.get_indexer(sample.index)
    global_explanation = explanation[sample_positions]
    output = FIGURES / "feature_importance" / run.selection_id
    macro = set(load_config("data.yaml")["macro_columns"])

    importance = pd.DataFrame({
        "selection_id": run.selection_id,
        "feature": features.columns,
        "mean_abs_shap": np.abs(global_explanation.values).mean(axis=0),
        "mean_shap": global_explanation.values.mean(axis=0),
        "is_macro": features.columns.isin(macro),
    }).sort_values("mean_abs_shap", ascending=False, kind="stable")
    write_csv(output / "shap_global.csv", importance)
    _save_plot(output / "shap_beeswarm.png", shap.plots.beeswarm, global_explanation)
    _save_plot(output / "shap_bar.png", shap.plots.bar, global_explanation)

    gain_text = ""
    if isinstance(estimator, XGBClassifier):
        gain = estimator.get_booster().get_score(importance_type="gain")
        gain_frame = pd.DataFrame({
            "selection_id": run.selection_id,
            "feature": features.columns,
            "mean_split_gain": [
                gain.get(name, gain.get(f"f{idx}", 0.0))
                for idx, name in enumerate(features.columns)
            ],
        }).sort_values("mean_split_gain", ascending=False, kind="stable")
        write_csv(output / "xgboost_gain.csv", gain_frame)
        gain_text = (
            f"\nThe three largest average training split gains are "
            f"{', '.join(gain_frame.head(3)['feature'])}. Gain measures average "
            "objective improvement for tree splits using a feature. SHAP instead "
            "measures contribution to individual prediction scores.\n"
        )
        gain_path = output / "xgboost_gain.png"
        if not gain_path.exists():
            fig, ax = plt.subplots(figsize=(8, 6))
            try:
                top = gain_frame.head(14).iloc[::-1]
                ax.barh(top["feature"], top["mean_split_gain"])
                ax.set_xlabel("Average split gain")
                fig.savefig(gain_path, bbox_inches="tight", dpi=180)
            finally:
                plt.close(fig)

    local_rows = []
    descriptions = []
    for point in local.itertuples(index=False):
        row_explanation = explanation[X_explain.index.get_loc(point.row_id)]
        _save_plot(output / f"shap_row_{point.row_id}.png", shap.plots.waterfall, row_explanation)
        local_rows.append(pd.DataFrame({
            "selection_id": run.selection_id,
            "row_id": point.row_id,
            "period": point.period,
            "actual": point.actual,
            "score": point.score,
            "base_value": float(row_explanation.base_values),
            "feature": features.columns,
            "transformed_value": features.loc[point.row_id].to_numpy(),
            "shap_value": row_explanation.values,
        }))
        strongest = int(np.abs(row_explanation.values).argmax())
        descriptions.append(
            f"- Row {point.row_id}, actual {point.actual}, score {point.score:.4f}: "
            f"largest absolute contribution {features.columns[strongest]} "
            f"({row_explanation.values[strongest]:+.4f})."
        )
    write_csv(output / "shap_local.csv", pd.concat(local_rows, ignore_index=True))

    macro_rows = importance.loc[importance["is_macro"]].head(5)
    macro_summary = ", ".join(macro_rows["feature"]) or "No macro features were present."
    write_report(
        FINDINGS / run.selection_id / "model_explainability.md",
        f"# Model explainability\n\n"
        f"Model: {run.candidate}. Selection ID: {run.selection_id}.\n\n"
        f"Global SHAP uses {len(sample)} randomly sampled held-out records. "
        f"The largest mean absolute contributions are {', '.join(importance.head(5)['feature'])}. "
        f"Macro features ordered by mean absolute SHAP: {macro_summary}.\n"
        f"{gain_text}\n"
        "## Local examples\n\n"
        "Examples are the highest-scored observed positive and negative records. "
        "For XGBoost, contributions sum to the raw log-odds margin; displayed "
        "feature values come from the fitted preprocessor.\n\n"
        + "\n".join(descriptions)
        + "\n\n## Availability and interpretation\n\n"
        "Client and prior-campaign fields can be used if available at scoring. "
        "Current contact channel and timing require a scheduled call, and the "
        "attempt number requires the current campaign history. Macro data must "
        "match the values published by the scoring date. The dataset does not "
        "record publication timestamps. Call duration is only known after the call. "
        "Gain and SHAP describe associations learned by the model; correlated "
        "macro indicators can share attribution and proxy for the campaign period.\n",
    )
    print(f"Saved SHAP plots and feature contributions: {output}")


if __name__ == "__main__":
    main()
