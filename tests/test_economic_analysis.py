"""Tests for DA-06 (src/analysis/economic_analysis.py). Synthetic data only — no raw data needed in CI."""
import numpy as np
import pandas as pd
import pytest

from src.analysis.economic_analysis import (
    MACRO,
    add_helpers,
    correlation_matrix,
    explained_by_period,
    feature_group_comparison,
    main,
    period_table,
    vif,
    within_year_correlation,
)


def _synthetic(n_per_month=60, seed=0):
    """Two 'years'. Macro values are fixed per month and fall over time; yes-rate rises in year 2 only."""
    rng = np.random.default_rng(seed)
    months = ["may", "jun", "jul", "aug", "mar", "apr", "may", "jun"]
    rows = []
    for k, m in enumerate(months):
        rate = 0.05 if k < 4 else 0.5
        level = 5 - 0.5 * k
        for _ in range(n_per_month):
            rows.append({
                "age": int(rng.integers(20, 70)), "job": rng.choice(["admin.", "student"]),
                "marital": "single", "education": "high.school", "default": "no", "housing": "yes",
                "loan": "no", "contact": rng.choice(["cellular", "telephone"]), "month": m,
                "day_of_week": rng.choice(["mon", "fri"]), "duration": 100, "campaign": int(rng.integers(1, 4)),
                "pdays": 999, "previous": 0, "poutcome": "nonexistent",
                "emp.var.rate": level, "cons.price.idx": 93 + 0.1 * level, "cons.conf.idx": -40 + (k % 3),
                "euribor3m": level + rng.normal(0, 0.01), "nr.employed": 5000 + 40 * level,
                "y": "yes" if rng.random() < rate else "no",
            })
    return pd.DataFrame(rows)


@pytest.fixture
def df():
    return add_helpers(_synthetic())


def test_helpers_add_year_and_time(df):
    assert set(df["year"]) == {2008, 2009}
    assert df["time_index"].iloc[0] == 0 and df["time_index"].iloc[-1] == 1
    assert set(df["y_bin"]) <= {0, 1}


def test_bad_target_raises():
    with pytest.raises(ValueError, match="Unexpected"):
        add_helpers(_synthetic().assign(y="maybe"))


def test_correlation_matrix_shape_and_diagonal(df):
    c = correlation_matrix(df)
    assert list(c.columns) == MACRO + ["time_index", "y_bin"]
    assert np.allclose(np.diag(c.fillna(1)), 1)


def test_vif_detects_collinearity(df):
    v = vif(df.assign(**{"cons.conf.idx": np.random.default_rng(1).normal(size=len(df))}))
    assert v["emp.var.rate"] > 10 and v["cons.conf.idx"] < 2


def test_macro_fully_explained_by_period(df):
    eta = explained_by_period(df)
    assert eta["emp.var.rate"] == pytest.approx(1.0)
    assert eta["euribor3m"] > 0.99


def test_within_year_correlation_smaller_than_overall(df):
    w = within_year_correlation(df, min_rows=50).set_index("feature")
    assert abs(w.loc["emp.var.rate", "overall"]) > abs(w.loc["emp.var.rate", "within_year_weighted"])


def test_period_table_counts(df):
    p = period_table(df)
    assert p["n"].sum() == len(df) and len(p) == 8
    assert (p["n_distinct_macro_tuples"] == 1).all()


def test_feature_group_comparison_runs(df):
    g = feature_group_comparison(df, n_splits=3)
    assert len(g) == 6 and set(g["feature_set"]) == {"base (no macro)", "macro only", "base + macro"}
    assert g["roc_auc"].between(0, 1).all()


def test_main_end_to_end(tmp_path):
    data = tmp_path / "bank.csv"
    _synthetic().to_csv(data, sep=";", index=False)
    out = main(["--data", str(data), "--fig", str(tmp_path / "c.png"), "--fig-time", str(tmp_path / "t.png"),
                "--tables-dir", str(tmp_path / "tables"), "--skip-models"])
    assert (tmp_path / "c.png").read_bytes()[:4] == b"\x89PNG"
    assert (tmp_path / "t.png").exists() and (tmp_path / "tables" / "economic_periods.csv").exists()
    assert out["groups"] is None


def test_vif_constant_column_is_nan(df):
    v = vif(df.assign(**{"cons.conf.idx": 1.0}))
    assert np.isnan(v["cons.conf.idx"]) and not np.isnan(v["euribor3m"])
