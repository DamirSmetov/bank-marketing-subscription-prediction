"""Cleaning steps: duplicates, "unknown" values and pdays = 999.

Run: python -m src.preprocessing.cleaning
Writes data/interim/bank_clean.csv and prints a short summary.

drop_duplicates() runs before the train/test split because it removes rows
from both X and y. The other steps are sklearn transformers, so whatever they
learn (for example the most frequent value) comes from the training set only.
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import PROJECT_ROOT, load_config
from src.data.load import load_raw

UNKNOWN = "unknown"
PDAYS_NOT_CONTACTED = 999
STRATEGIES = ("keep", "mode", "nan")


def drop_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate rows and keep the first copy.

    Row order and the original index are kept, so the dropped rows can be traced.
    """
    mask = df.duplicated(keep="first")
    return df.loc[~mask], int(mask.sum())


class PdaysTransformer(BaseEstimator, TransformerMixin):
    """Split pdays into a flag and a value.

    999 means "not contacted in a previous campaign". Read as a number, it would
    look like "contacted very long ago". So the transformer adds
    contacted_before (1 if pdays != 999) and replaces 999 with fill_value.
    It learns nothing from the data.
    """

    def __init__(self, fill_value: float = -1):
        self.fill_value = fill_value

    def fit(self, X: pd.DataFrame, y=None):
        if "pdays" not in X.columns:
            raise ValueError("Column pdays is missing")
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        not_contacted = X["pdays"] == PDAYS_NOT_CONTACTED
        X["contacted_before"] = (~not_contacted).astype(int)
        X.loc[not_contacted, "pdays"] = self.fill_value
        return X

    def get_feature_names_out(self, input_features=None):
        return [*self.feature_names_in_, "contacted_before"]


class UnknownHandler(BaseEstimator, TransformerMixin):
    """Handle the value "unknown" in categorical columns.

    strategy: "keep" leaves it as its own category, "mode" replaces it with the
    most frequent known value from fit(), "nan" turns it into NaN.
    per_column overrides the strategy for single columns.
    """

    def __init__(self, columns=None, strategy: str = "keep", per_column: dict | None = None):
        self.columns = columns
        self.strategy = strategy
        self.per_column = per_column

    def _strategy_for(self, col: str) -> str:
        return (self.per_column or {}).get(col, self.strategy)

    def fit(self, X: pd.DataFrame, y=None):
        cols = self.columns if self.columns is not None else load_config()["categorical"]
        for col in cols:
            if self._strategy_for(col) not in STRATEGIES:
                raise ValueError(f"Unknown strategy for {col}: {self._strategy_for(col)}")
        self.columns_ = [c for c in cols if c in X.columns]
        self.modes_ = {}
        for col in self.columns_:
            if self._strategy_for(col) == "mode":
                known = X.loc[X[col] != UNKNOWN, col]
                self.modes_[col] = known.mode().iloc[0]
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self.columns_:
            strategy = self._strategy_for(col)
            is_unknown = X[col] == UNKNOWN
            if strategy == "mode":
                X.loc[is_unknown, col] = self.modes_[col]
            elif strategy == "nan":
                X[col] = X[col].where(~is_unknown)
        return X

    def get_feature_names_out(self, input_features=None):
        return list(self.feature_names_in_)


def build_cleaning_steps(cfg: dict | None = None) -> list:
    """Cleaning steps for an sklearn Pipeline, configured from configs/preprocessing.yaml."""
    cfg = cfg or load_config("preprocessing.yaml")
    return [
        ("unknown", UnknownHandler(strategy=cfg["unknown_strategy"],
                                   per_column=cfg.get("unknown_per_column") or {})),
        ("pdays", PdaysTransformer(fill_value=cfg["pdays_fill_value"])),
    ]


def main() -> pd.DataFrame:
    cfg = load_config("preprocessing.yaml")
    df = load_raw()

    removed = 0
    if cfg["drop_duplicates"]:
        df, removed = drop_duplicates(df)

    # Only steps that learn nothing are applied to the full file here.
    # The "mode" strategy is fitted on train inside the main pipeline.
    clean = PdaysTransformer(cfg["pdays_fill_value"]).fit_transform(df)

    out = PROJECT_ROOT / "data" / "interim" / "bank_clean.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out, index=False)

    print(f"Removed duplicates: {removed}; rows left: {len(clean)}")
    print(f"contacted_before = 1: {int(clean['contacted_before'].sum())} rows")
    print(f"Saved: {out}")
    return clean


if __name__ == "__main__":
    main()