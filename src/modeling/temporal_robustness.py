"""Describe score and feature stability across periods in a random holdout."""

import json
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.modeling.evaluation import REPORT_PATH, append_modeling_findings, evaluate_binary
from src.modeling.models import RANDOM_STATE
from src.modeling.post_evaluation import EXPERIMENTS, FINDINGS, load_final_run, write_csv, write_report


def main() -> None:
    """Report historical time slices and per-year raw-feature permutation AP."""
    run = load_final_run()
    predictions = run.predictions.assign(year=run.predictions["period"].str[:4])
    rows = []
    for unit in ("year", "period"):
        for label, frame in predictions.groupby(unit, sort=True):
            rate = float(frame["actual"].mean())
            metrics = (
                evaluate_binary(frame["actual"], frame["score"], threshold=run.threshold)
                if frame["actual"].nunique() == 2
                else {}
            )
            rows.append({
                "selection_id": run.selection_id,
                "unit": "month" if unit == "period" else unit,
                "window": label,
                "rows": len(frame),
                "positives": int(frame["actual"].sum()),
                "positive_rate": rate,
                "mean_score": float(frame["score"].mean()),
                "average_precision": metrics.get("average_precision", np.nan),
                "ap_above_prevalence": metrics.get("average_precision", np.nan) - rate,
                "roc_auc": metrics.get("roc_auc", np.nan),
                "precision": metrics.get("precision", np.nan),
                "recall": metrics.get("recall", np.nan),
                "f1": metrics.get("f1", np.nan),
            })
    metrics_by_period = pd.DataFrame(rows)
    target = EXPERIMENTS / run.selection_id
    write_csv(target / "temporal_robustness.csv", metrics_by_period)

    importance_rows = []
    profile_rows = []
    for year, frame in predictions.groupby("year", sort=True):
        X = run.split.test.X.loc[frame["row_id"].to_numpy()]
        y = run.split.test.y.loc[X.index]
        for feature in X.select_dtypes(include="number"):
            profile_rows.append({
                "selection_id": run.selection_id,
                "year": year,
                "feature": feature,
                "count": int(X[feature].count()),
                "mean": float(X[feature].mean()),
                "std": float(X[feature].std()),
            })
        for feature in X.select_dtypes(exclude="number"):
            distribution = X[feature].value_counts(normalize=True, dropna=False)
            profile_rows.append({
                "selection_id": run.selection_id,
                "year": year,
                "feature": feature,
                "count": len(X),
                "category_shares": json.dumps(
                    {str(value): float(share) for value, share in distribution.items()},
                    sort_keys=True,
                ),
            })
        if y.nunique() < 2:
            continue
        importance = permutation_importance(
            run.model, X, y, scoring="average_precision", n_repeats=5,
            random_state=RANDOM_STATE, n_jobs=1,
        )
        for feature, mean, std in zip(X.columns, importance.importances_mean, importance.importances_std):
            importance_rows.append({
                "selection_id": run.selection_id,
                "year": year,
                "feature": feature,
                "ap_decrease_mean": mean,
                "ap_decrease_std": std,
            })

    importances = pd.DataFrame(importance_rows).sort_values(
        ["year", "ap_decrease_mean"], ascending=[True, False], kind="stable"
    )
    write_csv(target / "feature_importance_by_year.csv", importances)
    write_csv(target / "feature_distribution_by_year.csv", pd.DataFrame(profile_rows))

    years = metrics_by_period.loc[metrics_by_period["unit"].eq("year")]
    lines = [
        "# Temporal robustness",
        "",
        f"Model: {run.candidate}. Selection ID: {run.selection_id}.",
        "",
        "| Derived year | Rows | Positive rate | Mean score | AP | AP above prevalence | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for year in years.itertuples(index=False):
        lines.append(
            f"| {year.window} | {year.rows} | {year.positive_rate:.1%} | "
            f"{year.mean_score:.4f} | {year.average_precision:.4f} | "
            f"{year.ap_above_prevalence:+.4f} | {year.roc_auc:.4f} |"
        )
    lowest = years.loc[years["positive_rate"].idxmin()]
    highest = years.loc[years["positive_rate"].idxmax()]
    lines.extend([
        "",
        f"The positive rate ranges from {lowest.positive_rate:.1%} ({lowest.window}) "
        f"to {highest.positive_rate:.1%} ({highest.window}). Read AP alongside the "
        "positive rate of the same slice.",
        "",
        "## Feature distribution and importance",
        "",
        "The feature profile CSV contains yearly numeric means and standard deviations "
        "and categorical shares. Permutation importance measures the drop in AP after "
        "shuffling one raw feature within a year. Correlated features can share or mask "
        "importance across slices.",
        "",
    ])
    for year, frame in importances.groupby("year", sort=True):
        features = ", ".join(frame.head(3)["feature"])
        lines.append(f"- {year} top three by mean AP decrease: {features}.")
    ranks = importances.pivot(index="feature", columns="year", values="ap_decrease_mean").rank()
    lines.extend(["", "Pairwise rank correlations across years:"])
    for left, right in combinations(ranks.columns, 2):
        correlation = ranks[left].corr(ranks[right])
        lines.append(f"- {left} vs {right}: {correlation:.3f}.")
    lines.extend([
        "",
        "Years and months are reconstructed from the published row order. Small monthly "
        "slices are unstable and single-class months have blank ranking metrics. "
        "The frozen model was trained on a stratified random mixture of the same years. "
        "These slices describe historical heterogeneity and cannot establish out-of-time "
        "robustness or distinguish concept drift from changes in campaign mix.",
    ])
    path = FINDINGS / run.selection_id / "temporal_robustness.md"
    write_report(path, "\n".join(lines) + "\n")

    marker = f"<!-- follow-up: {run.selection_id} -->"
    existing = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    reports = [
        path.with_name(filename)
        for filename in (
            "overfitting.md", "model_explainability.md", "business_simulation.md",
            "duration_leakage.md", "temporal_robustness.md",
        )
    ]
    if marker not in existing and all(report.exists() for report in reports):
        links = [
            f"- [{report.stem.replace('_', ' ').title()}]"
            f"({report.relative_to(REPORT_PATH.parent).as_posix()})"
            for report in reports
        ]
        append_modeling_findings(
            f"## Final model follow-up\n\n{marker}\n\n"
            f"The frozen selection is **{run.candidate}** under stratified random validation. "
            "The follow-up reports cover the training gap, the interpretation of model scores, "
            "historical contact prioritization, post-call leakage, and sensitivity to time slices.\n\n"
            + "\n".join(links)
        )
    print(f"Saved historical time slices: {path}")


if __name__ == "__main__":
    main()
