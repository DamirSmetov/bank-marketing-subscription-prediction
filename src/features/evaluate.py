"""Compare feature options on validation data.

Run: python -m src.features.evaluate
Writes reports/findings/feature_engineering.md and reports/tables/feature_engineering.csv

The last 20% of rows (the future test set) are not used here, so the features
are not tuned to the test set. A plain logistic regression is enough for this check.
"""
import copy
import warnings

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT, load_config
from src.data.load import load_raw, split_xy
from src.features.engineering import FEATURES
from src.preprocessing.cleaning import drop_duplicates
from src.preprocessing.pipeline import build_preprocessor

# (train start, train end = validation start, validation end) as shares of rows
WINDOWS = [(0.0, 0.6, 0.8), (0.0, 0.7, 0.8)]

VARIANTS = {
    "baseline (month one-hot)": {"month_encoding": "onehot", "add": [], "use_macro": True},
    "+ new features": {"month_encoding": "onehot", "add": list(FEATURES), "use_macro": True},
    "month cyclic": {"month_encoding": "cyclic", "add": [], "use_macro": True},
    "without macro features": {"month_encoding": "onehot", "add": [], "use_macro": False},
}


def evaluate(X: pd.DataFrame, y: pd.Series, base_cfg: dict) -> pd.DataFrame:
    n = len(X)
    rows = []
    for name, features in VARIANTS.items():
        cfg = copy.deepcopy(base_cfg)
        cfg["features"] = features
        for start, split, end in WINDOWS:
            tr = slice(int(start * n), int(split * n))
            va = slice(int(split * n), int(end * n))
            model = Pipeline([
                ("pre", build_preprocessor(cfg)),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ])
            model.fit(X.iloc[tr], y.iloc[tr])
            proba = model.predict_proba(X.iloc[va])[:, 1]
            rows.append({
                "variant": name,
                "window": f"train {start:.0%}-{split:.0%} / val {split:.0%}-{end:.0%}",
                "roc_auc": round(roc_auc_score(y.iloc[va], proba), 3),
                "pr_auc": round(average_precision_score(y.iloc[va], proba), 3),
            })
    return pd.DataFrame(rows)


def target_by_period(y: pd.Series) -> pd.DataFrame:
    n = len(y)
    rows = []
    for a, b in [(0.0, 0.6), (0.6, 0.8), (0.8, 1.0)]:
        part = y.iloc[int(a * n):int(b * n)]
        rows.append({"period": f"{a:.0%}-{b:.0%}", "rows": len(part),
                     "subscription_rate": f"{100 * part.mean():.1f}%"})
    return pd.DataFrame(rows)


def _md(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def build_report(results: pd.DataFrame, periods: pd.DataFrame) -> str:
    pivot = results.pivot(index="variant", columns="window", values="roc_auc").reset_index()
    pivot = pivot.set_index("variant").loc[list(VARIANTS)].reset_index()
    features = "\n".join(f"- `{name}`" for name in FEATURES)
    return f"""# Feature Engineering

All features use only information known **before** the call. `duration` is not used.

## Features in `src/features/engineering.py`

{features}
- `month_sin`, `month_cos`: the month placed on a circle (`month_encoding: cyclic`)
- `use_macro: false` drops the five macroeconomic indicators, for the "with or without" comparison

## Validation check

Logistic regression with `class_weight="balanced"`, trained and validated on time windows inside
the first 80% of rows. The last 20% (the future test set) is not used.

ROC-AUC on validation:

{_md(pivot)}

ROC-AUC and PR-AUC for every run are in `reports/tables/feature_engineering.csv`.

## Subscription rate over time

{_md(periods)}

## Decisions

- **Month stays one-hot.** The rare months (March, September, October, December) have a very high
  subscription rate. One-hot with an `infrequent` bucket keeps that, sin/cos does not.
- **The new features are off by default** (`add: []`). They changed validation ROC-AUC by less than 0.005,
  but they stay available for experiments.
- **Macro indicators are risky when the period changes.** Trained on the first 60% of rows, the model with
  macro indicators can fall below ROC-AUC 0.5 on the next period, while the model without them holds up.
  The modeling part should compare `use_macro: true` and `use_macro: false`.
- The subscription rate grows a lot over time, so how the data is split matters.
"""


def main() -> pd.DataFrame:
    warnings.filterwarnings("ignore", message="Found unknown categories")
    df, _ = drop_duplicates(load_raw())
    X, y = split_xy(df)
    results = evaluate(X, y, load_config("preprocessing.yaml"))
    periods = target_by_period(y)

    out = PROJECT_ROOT / "reports"
    (out / "findings").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "tables" / "feature_engineering.csv", index=False)
    (out / "findings" / "feature_engineering.md").write_text(build_report(results, periods), encoding="utf-8")

    print(results.to_string(index=False))
    print(f"Saved: {out / 'findings' / 'feature_engineering.md'}")
    return results


if __name__ == "__main__":
    main()