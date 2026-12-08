"""Outlier capping with thresholds learned from the training set.

Run: python -m src.preprocessing.outliers
Writes reports/findings/outlier_treatment.md and reports/tables/outlier_bounds.csv

fit() learns the thresholds on train, transform() applies them to any data.
Rows are never dropped: values beyond a threshold are set to the threshold.
"""
from pathlib import Path

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import PROJECT_ROOT, load_config
from src.data.load import load_raw
from src.preprocessing.cleaning import drop_duplicates

METHODS = ("quantile", "iqr")


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Cap numeric columns at thresholds learned in fit().

    columns maps a column to (lower, upper). With method="quantile" these are
    quantiles such as 0.99. With method="iqr" only None matters: None means
    that side is not capped.
    """

    def __init__(self, columns: dict | None = None, method: str = "quantile", iqr_k: float = 1.5):
        self.columns = columns
        self.method = method
        self.iqr_k = iqr_k

    def fit(self, X: pd.DataFrame, y=None):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method}")
        columns = self.columns or {}
        missing = [c for c in columns if c not in X.columns]
        if missing:
            raise ValueError(f"Columns not found: {missing}")

        self.bounds_ = {}
        for col, (low_q, high_q) in columns.items():
            s = X[col]
            if self.method == "quantile":
                low = s.quantile(low_q) if low_q is not None else None
                high = s.quantile(high_q) if high_q is not None else None
            else:
                q1, q3 = s.quantile([0.25, 0.75])
                iqr = q3 - q1
                low = q1 - self.iqr_k * iqr if low_q is not None else None
                high = q3 + self.iqr_k * iqr if high_q is not None else None
            self.bounds_[col] = (low, high)
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, (low, high) in self.bounds_.items():
            X[col] = X[col].clip(lower=low, upper=high)
        return X

    def count_capped(self, X: pd.DataFrame) -> dict:
        """How many values in each column would be changed."""
        counts = {}
        for col, (low, high) in self.bounds_.items():
            below = (X[col] < low).sum() if low is not None else 0
            above = (X[col] > high).sum() if high is not None else 0
            counts[col] = int(below + above)
        return counts

    def get_feature_names_out(self, input_features=None):
        return list(self.feature_names_in_)


def build_outlier_step(cfg: dict | None = None) -> tuple[str, OutlierCapper]:
    """Pipeline step configured from configs/preprocessing.yaml."""
    cfg = (cfg or load_config("preprocessing.yaml"))["outliers"]
    columns = {col: tuple(qs) for col, qs in (cfg.get("columns") or {}).items()}
    return "outliers", OutlierCapper(columns=columns, method=cfg["method"], iqr_k=cfg["iqr_k"])


def _share_above(df: pd.DataFrame, col: str, value: float) -> tuple[float, float]:
    """Percent of rows above value and the subscription rate among them."""
    mask = df[col] > value
    share = 100 * mask.mean()
    rate = 100 * (df.loc[mask, "y"] == "yes").mean() if mask.any() else float("nan")
    return round(share, 2), round(rate, 1)


def build_report(train: pd.DataFrame, test: pd.DataFrame, capper: OutlierCapper) -> tuple[str, pd.DataFrame]:
    capped_train = capper.count_capped(train)
    capped_test = capper.count_capped(test)
    rows = [{"column": col, "lower": low, "upper": high,
             "capped_train": capped_train[col], "capped_test": capped_test[col]}
            for col, (low, high) in capper.bounds_.items()]
    bounds = pd.DataFrame(rows)

    age_q99 = train["age"].quantile(0.99)
    age_tr = _share_above(train, "age", age_q99)
    age_te = _share_above(test, "age", age_q99)
    camp_high = capper.bounds_.get("campaign", (None, None))[1]
    camp_rate = _share_above(train, "campaign", camp_high)[1] if camp_high is not None else "n/a"

    table = "\n".join(
        ["| column | lower | upper | capped in train | capped in test |", "|---|---|---|---|---|"]
        + [f"| {r.column} | {r.lower} | {r.upper} | {r.capped_train} | {r.capped_test} |"
           for r in bounds.itertuples()]
    )
    report = f"""# Outlier Treatment

Method: **{capper.method}** capping. Thresholds are learned on the train part and then applied
to the test part. No rows are dropped: values beyond a threshold are set to the threshold.

For this report the data (after removing duplicates) is split by time: the first 80% of rows
are train ({len(train)} rows) and the last 20% are test ({len(test)} rows). The final split
is set in the modeling part.

## Thresholds

{table}

## Decisions by column

| Column | Decision | Reason |
|---|---|---|
| `campaign` | cap at the 99th percentile of train | long right tail (max {train['campaign'].max()}); only {camp_rate}% of clients above the threshold subscribe, so the extreme values add nothing |
| `age` | **not capped** | every value from 17 to 98 is a real client; see the time shift below |
| `previous` | not capped | small counter from 0 to 7 |
| `pdays` | not capped | 999 is handled as a flag in the cleaning step |
| `duration` | not used in the main model | known only after the call |
| macro indicators | not capped | one value per month, no errors |

## Why `age` is not capped

The 99th percentile of `age` in train is **{age_q99:.0f}**.

| Part | Clients older than {age_q99:.0f} | Subscription rate among them |
|---|---|---|
| train | {age_tr[0]}% | {age_tr[1]}% |
| test | {age_te[0]}% | {age_te[1]}% |

In the later period the bank called many more older clients, and they subscribed often.
Capping `age` at the train threshold would turn all of them into the same age and remove this signal.
"""
    return report, bounds


def main(out_dir: Path | None = None) -> pd.DataFrame:
    out_dir = Path(out_dir) if out_dir else PROJECT_ROOT / "reports"
    (out_dir / "findings").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    df, _ = drop_duplicates(load_raw())
    n_train = int(len(df) * 0.8)
    train, test = df.iloc[:n_train], df.iloc[n_train:]

    _, capper = build_outlier_step()
    capper.fit(train)
    report, bounds = build_report(train, test, capper)

    (out_dir / "findings" / "outlier_treatment.md").write_text(report, encoding="utf-8")
    bounds.to_csv(out_dir / "tables" / "outlier_bounds.csv", index=False)
    print(bounds.to_string(index=False))
    print(f"Saved: {out_dir / 'findings' / 'outlier_treatment.md'}")
    return bounds


if __name__ == "__main__":
    main()
