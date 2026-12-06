"""Feature engineering (EPIC 2, #15).

Все новые признаки строятся только из того, что известно ДО звонка.
duration сюда не попадает: это утечка (длительность разговора известна только после него).

Признаки:
  month_sin, month_cos  — циклическое кодирование месяца (декабрь рядом с январём);
                          работает даже для месяцев, которых нет в train (сентябрь)
  campaign_log          — log(1 + campaign): сглаживает длинный хвост числа звонков
  age_60_plus           — 1, если возраст ≥ 60 (в поздний период таких клиентов много, и они чаще подписываются)
  previously_contacted  — 1, если previous > 0 (клиента уже звали в прошлой кампании)
  has_any_loan          — 1, если есть жилищный или потребительский кредит
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
          "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}

# имя признака → (функция, тип: "numeric" масштабируется, "flag" — уже 0/1)
FEATURES = {
    "campaign_log": (lambda X: np.log1p(X["campaign"]), "numeric"),
    "age_60_plus": (lambda X: (X["age"] >= 60).astype(int), "flag"),
    "previously_contacted": (lambda X: (X["previous"] > 0).astype(int), "flag"),
    "has_any_loan": (lambda X: ((X["housing"] == "yes") | (X["loan"] == "yes")).astype(int), "flag"),
}
MONTH_FEATURES = ["month_sin", "month_cos"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Добавляет новые признаки. Ничего не учит на данных — утечки нет."""

    def __init__(self, add: list | None = None, month_encoding: str = "cyclic"):
        self.add = add
        self.month_encoding = month_encoding

    def fit(self, X: pd.DataFrame, y=None):
        unknown = [f for f in (self.add or []) if f not in FEATURES]
        if unknown:
            raise ValueError(f"Неизвестные признаки: {unknown}. Доступны: {list(FEATURES)}")
        if self.month_encoding not in ("cyclic", "onehot"):
            raise ValueError(f"month_encoding должен быть cyclic или onehot, получено: {self.month_encoding}")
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
                raise ValueError(f"Неизвестные месяцы: {X.loc[month_num.isna(), 'month'].unique()}")
            X["month_sin"] = np.sin(2 * np.pi * month_num / 12)
            X["month_cos"] = np.cos(2 * np.pi * month_num / 12)
        return X

    def new_numeric(self) -> list[str]:
        """Новые признаки, которые нужно масштабировать."""
        cols = [f for f in (self.add or []) if FEATURES[f][1] == "numeric"]
        return cols + (MONTH_FEATURES if self.month_encoding == "cyclic" else [])

    def new_flags(self) -> list[str]:
        """Новые признаки 0/1 — без масштабирования."""
        return [f for f in (self.add or []) if FEATURES[f][1] == "flag"]

    def get_feature_names_out(self, input_features=None):
        extra = list(self.add or []) + (MONTH_FEATURES if self.month_encoding == "cyclic" else [])
        return [*self.feature_names_in_, *extra]
