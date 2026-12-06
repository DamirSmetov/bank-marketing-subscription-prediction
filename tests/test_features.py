import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.features.engineering import FEATURES, FeatureEngineer
from src.preprocessing.pipeline import build_preprocessor


@pytest.fixture
def X():
    return pd.DataFrame({
        "age": [25, 60, 75],
        "campaign": [1, 3, 40],
        "previous": [0, 2, 0],
        "housing": ["yes", "no", "unknown"],
        "loan": ["no", "no", "yes"],
        "month": ["jan", "dec", "sep"],
    })


def test_all_features_added(X):
    out = FeatureEngineer(add=list(FEATURES)).fit_transform(X)
    assert out["age_60_plus"].tolist() == [0, 1, 1]
    assert out["previously_contacted"].tolist() == [0, 1, 0]
    assert out["has_any_loan"].tolist() == [1, 0, 1]
    assert out["campaign_log"].tolist() == pytest.approx(np.log1p([1, 3, 40]).tolist())


def test_cyclic_month_neighbours(X):
    out = FeatureEngineer(month_encoding="cyclic").fit_transform(X)
    jan = out.loc[0, ["month_sin", "month_cos"]].to_numpy(dtype=float)
    dec = out.loc[1, ["month_sin", "month_cos"]].to_numpy(dtype=float)
    sep = out.loc[2, ["month_sin", "month_cos"]].to_numpy(dtype=float)
    assert np.linalg.norm(jan - dec) < np.linalg.norm(jan - sep)   # декабрь ближе к январю, чем сентябрь


def test_onehot_month_adds_nothing(X):
    out = FeatureEngineer(add=[], month_encoding="onehot").fit_transform(X)
    assert list(out.columns) == list(X.columns)


def test_does_not_modify_input(X):
    before = X.copy()
    FeatureEngineer(add=list(FEATURES), month_encoding="cyclic").fit_transform(X)
    pd.testing.assert_frame_equal(X, before)


def test_numeric_and_flag_lists():
    fe = FeatureEngineer(add=list(FEATURES), month_encoding="cyclic")
    assert set(fe.new_numeric()) == {"campaign_log", "month_sin", "month_cos"}
    assert set(fe.new_flags()) == {"age_60_plus", "previously_contacted", "has_any_loan"}


def test_unknown_feature_raises(X):
    with pytest.raises(ValueError):
        FeatureEngineer(add=["duration_squared"]).fit(X)


def test_bad_month_encoding(X):
    with pytest.raises(ValueError):
        FeatureEngineer(month_encoding="random").fit(X)


def test_unknown_month_value(X):
    X.loc[0, "month"] = "smarch"
    with pytest.raises(ValueError):
        FeatureEngineer(month_encoding="cyclic").fit_transform(X)


# --- интеграция с полным pipeline -----------------------------------------

def make_full_X(n=200, seed=0):
    rng = np.random.default_rng(seed)
    cfg = load_config()
    X = pd.DataFrame({c: rng.normal(size=n) for c in cfg["numerical"]})
    X["age"] = rng.integers(18, 90, size=n)
    X["campaign"] = rng.integers(1, 40, size=n)
    X["pdays"] = rng.choice([999, 3], size=n)
    X["previous"] = rng.integers(0, 3, size=n)
    for c in cfg["categorical"]:
        X[c] = rng.choice(["yes", "no", "unknown"], size=n)
    X["month"] = rng.choice(["may", "jun", "dec"], size=n)
    return X


def make_cfg(features):
    return {
        "unknown_strategy": "keep", "unknown_per_column": {}, "pdays_fill_value": -1,
        "outliers": {"method": "quantile", "iqr_k": 1.5, "columns": {"campaign": [None, 0.99]}},
        "encoding": {"method": "onehot", "min_frequency": 0.001},
        "scaling": {"method": "standard"},
        "features": features,
    }


def test_pipeline_with_all_features():
    out = build_preprocessor(make_cfg(
        {"month_encoding": "cyclic", "add": list(FEATURES), "use_macro": True}
    )).fit_transform(make_full_X())
    for col in [*FEATURES, "month_sin", "month_cos"]:
        assert col in out.columns
    assert not any(c.startswith("month_") and c not in ("month_sin", "month_cos") for c in out.columns)
    assert set(out["age_60_plus"].unique()) <= {0, 1}          # флаг не масштабируется
    assert not out.isna().any().any()


def test_pipeline_without_macro():
    out = build_preprocessor(make_cfg(
        {"month_encoding": "onehot", "add": [], "use_macro": False}
    )).fit_transform(make_full_X())
    for col in load_config()["macro_columns"]:
        assert col not in out.columns
    assert "month_may" in out.columns
