"""Проверка вариантов feature engineering на валидации (EPIC 2, #15).

Запуск:  python -m src.features.evaluate
Результат: reports/findings/feature_engineering.md и reports/tables/feature_engineering.csv

Важно: последние 20% данных (будущий test) здесь НЕ используются.
Сравнение идёт на валидационных окнах внутри первых 80%, чтобы не подгонять признаки под test.
Модель — простая логистическая регрессия: это проверка признаков, а не выбор модели.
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

# (начало train, конец train = начало валидации, конец валидации) — доли от числа строк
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

All features use only information known **before** the call. `duration` is excluded (leakage).

## Implemented features (`src/features/engineering.py`)

{features}
- `month_sin`, `month_cos` — cyclic month encoding (option `month_encoding: cyclic`)
- `use_macro: false` — drops the 5 macroeconomic indicators (for the ML experiment "with vs without")

## Validation check

Logistic regression (`class_weight="balanced"`), chronological windows inside the first 80% of the data.
The last 20% (future test set) is **not used** here.

ROC-AUC on validation:

{_md(pivot)}

Full results (ROC-AUC and PR-AUC): `reports/tables/feature_engineering.csv`.

## Target rate changes over time

{_md(periods)}

## Decisions

- **Month stays one-hot** (default). Rare months (March, September, October, December) have a very high
  subscription rate; one-hot with an `infrequent` bucket keeps this, cyclic sin/cos does not.
- **New features are off by default** (`add: []`): they changed validation ROC-AUC by less than 0.005.
  They stay available for ML experiments and for interpretation.
- **Macro features are a risk under time shift.** When train covers only the first period, the model with
  macro indicators can fall below ROC-AUC 0.5 on the next period, while the model without them stays stable.
  The ML part should compare both variants (`use_macro: true / false`).
- The subscription rate grows strongly over time, so the chronological split matters a lot.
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
