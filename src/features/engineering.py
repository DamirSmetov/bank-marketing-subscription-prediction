"""Extra features built only from information known before the call.

month_sin, month_cos   month placed on a circle, so December sits next to January
campaign_log           log(1 + campaign), shortens the long tail of call counts
age_60_plus            1 if the client is 60 or older
previously_contacted   1 if previous > 0
has_any_loan           1 if the client has a housing or personal loan
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
          "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}

# name: (function, kind). "numeric" features are scaled, "flag" features are already 0/1.
FEATURES = {
    "campaign_log": (lambda X: np.log1p(X["campaign"]), "numeric"),
    "age_60_plus": (lambda X: (X["age"] >= 60).astype(int), "flag"),
    "previously_contacted": (lambda X: (X["previous"] > 0).astype(int), "flag"),
    "has_any_loan": (lambda X: ((X["housing"] == "yes") | (X["loan"] == "yes")).astype(int), "flag"),
}
MONTH_FEATURES = ["month_sin", "month_cos"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add the selected extra features. Learns nothing from the data."""

    def __init__(self, add: list | None = None, month_encoding: str = "cyclic"):
        self.add = add
        self.month_encoding = month_encoding

    def fit(self, X: pd.DataFrame, y=None):
        unknown = [f for f in (self.add or []) if f not in FEATURES]
        if unknown:
            raise ValueError(f"Unknown features: {unknown}. Available: {list(FEATURES)}")
        if self.month_encoding not in ("cyclic", "onehot"):
            raise ValueError(f"month_encoding must be cyclic or onehot, got {self.month_encoding}")
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for name in self.add or []:
            func, _ = FEATURES[name]
            X[name] = func(X)
        if self.month_encoding == "cyclic":
            month_num = X["month"].map(MONTHS)
            if month_num.isna().any():
                raise ValueError(f"Unknown months: {X.loc[month_num.isna(), 'month'].unique()}")
            X["month_sin"] = np.sin(2 * np.pi * month_num / 12)
            X["month_cos"] = np.cos(2 * np.pi * month_num / 12)
        return X

    def new_numeric(self) -> list[str]:
        """New features that need scaling."""
        cols = [f for f in (self.add or []) if FEATURES[f][1] == "numeric"]
        return cols + (MONTH_FEATURES if self.month_encoding == "cyclic" else [])

    def new_flags(self) -> list[str]:
        """New 0/1 features that are not scaled."""
        return [f for f in (self.add or []) if FEATURES[f][1] == "flag"]

    def get_feature_names_out(self, input_features=None):
        extra = list(self.add or []) + (MONTH_FEATURES if self.month_encoding == "cyclic" else [])
        return [*self.feature_names_in_, *extra]