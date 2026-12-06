import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.features.pca import components_for, make_pca, top_loadings
from src.preprocessing.pipeline import build_preprocessor


def make_X(n=300, seed=0):
    rng = np.random.default_rng(seed)
    cfg = load_config()
    X = pd.DataFrame({c: rng.normal(size=n) for c in cfg["numerical"]})
    X["age"] = rng.integers(18, 90, size=n)
    X["campaign"] = rng.integers(1, 40, size=n)
    X["pdays"] = rng.choice([999, 3], size=n)
    X["previous"] = rng.integers(0, 3, size=n)
    for c in cfg["categorical"]:
        X[c] = rng.choice(["yes", "no", "unknown"], size=n)
    return X


def make_cfg(pca):
    return {
        "unknown_strategy": "keep", "unknown_per_column": {}, "pdays_fill_value": -1,
        "outliers": {"method": "quantile", "iqr_k": 1.5, "columns": {"campaign": [None, 0.99]}},
        "encoding": {"method": "onehot", "min_frequency": 0.001},
        "scaling": {"method": "standard"},
        "features": {"month_encoding": "onehot", "add": [], "use_macro": True},
        "pca": pca,
    }


def test_components_for():
    ratio = np.array([0.5, 0.3, 0.15, 0.05])
    assert components_for(ratio, [0.8, 0.95, 0.99]) == {0.8: 2, 0.95: 3, 0.99: 4}


def test_make_pca_bad_share():
    with pytest.raises(ValueError):
        make_pca(1.5)


def test_pca_disabled_by_default_in_pipeline():
    pre = build_preprocessor(make_cfg({"enabled": False}))
    assert "pca" not in pre.named_steps


def test_pca_reduces_dimension():
    X = make_X()
    without = build_preprocessor(make_cfg({"enabled": False})).fit_transform(X)
    with_pca = build_preprocessor(make_cfg({"enabled": True, "n_components": 5})).fit_transform(X)
    assert with_pca.shape == (len(X), 5)
    assert without.shape[1] > 5


def test_pca_variance_share():
    X = make_X()
    pre = build_preprocessor(make_cfg({"enabled": True, "n_components": 0.9})).fit(X)
    assert pre.named_steps["pca"].explained_variance_ratio_.sum() >= 0.9


def test_pca_fitted_on_train_only():
    X_tr, X_te = make_X(seed=1), make_X(seed=2)
    pre = build_preprocessor(make_cfg({"enabled": True, "n_components": 3})).fit(X_tr)
    comps = pre.named_steps["pca"].components_.copy()
    pre.transform(X_te)
    np.testing.assert_array_equal(pre.named_steps["pca"].components_, comps)


def test_top_loadings():
    X = make_X()
    Z = build_preprocessor(make_cfg({"enabled": False})).fit_transform(X)
    pca = make_pca(3).fit(Z)
    table = top_loadings(pca, Z.columns, n_components=2, top=4)
    assert len(table) == 8
    assert set(table["component"]) == {"PC1", "PC2"}
