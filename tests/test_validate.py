import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import load_config
from src.preprocessing.pipeline import build_preprocessor
from src.preprocessing.validate import (
    check_no_leakage,
    check_row_independence,
    check_schema,
    merge,
    run_all,
)


def make_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    cfg = load_config()
    X = pd.DataFrame({c: rng.normal(size=n) for c in cfg["numerical"]})
    X["age"] = rng.integers(18, 90, size=n)
    X["campaign"] = rng.integers(1, 40, size=n)
    X["pdays"] = rng.choice([999, 3], size=n)
    X["previous"] = rng.integers(0, 3, size=n)
    for c in cfg["categorical"]:
        X[c] = rng.choice(["yes", "no", "unknown"], size=n)
    X["month"] = rng.choice(["may", "jun", "jul"], size=n)
    y = pd.Series((X["age"] > 60).astype(int), name="y")
    return X, y


@pytest.fixture
def cfg():
    return load_config("preprocessing.yaml")


def test_all_checks_pass_on_synthetic_data(cfg):
    X, y = make_data(n=5000)   # окно валидации должно быть не слишком маленьким
    results = run_all(X, y, cfg, load_config())
    assert (results["status"] == "PASS").all(), results.to_string()


def test_leakage_check_detects_duration():
    out = pd.DataFrame({"age": [1.0], "duration": [2.0]})
    ok, _ = check_no_leakage(out, load_config())
    assert not ok


def test_schema_check_detects_nan():
    tr = pd.DataFrame({"a": [1.0, np.nan]})
    ok, details = check_schema(tr, tr)
    assert not ok and "NaN" in details


def test_schema_check_detects_column_mismatch():
    ok, _ = check_schema(pd.DataFrame({"a": [1.0]}), pd.DataFrame({"b": [1.0]}))
    assert not ok


class LeakyBatchMean(BaseEstimator, TransformerMixin):
    """Плохой трансформер: в transform использует среднее по текущей пачке строк."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X - X.mean()


def test_row_independence_detects_batch_leak():
    X = pd.DataFrame({"a": np.arange(10, dtype=float)})
    ok, _ = check_row_independence(LeakyBatchMean().fit(X), X, n_rows=10)
    assert not ok


def test_row_independence_passes_for_real_pipeline(cfg):
    X, _ = make_data()
    pre = build_preprocessor(cfg).fit(X.iloc[:400])
    ok, _ = check_row_independence(pre, X.iloc[400:], n_rows=50)
    assert ok


def test_merge_is_deep_and_does_not_modify_base():
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    out = merge(base, {"a": {"y": 5}})
    assert out == {"a": {"x": 1, "y": 5}, "b": 3}
    assert base["a"]["y"] == 2
