"""Tests for DA-04 (src/analysis/numerical_eda.py). Synthetic data only — no raw data needed in CI."""
import numpy as np
import pandas as pd
import pytest

from src.analysis.numerical_eda import (
    SUMMARY_COLUMNS,
    main,
    numerical_columns,
    summarize_feature,
    summarize_numerical,
    yes_rate_by_quantile_bin,
)


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 200
    y = np.array(["no"] * 160 + ["yes"] * 40)
    return pd.DataFrame({
        "age": np.r_[rng.integers(20, 60, 160), rng.integers(20, 60, 40)],
        "duration": np.r_[rng.integers(50, 200, 160), rng.integers(300, 900, 40)],  # yes clearly higher
        "pdays": np.r_[np.full(150, 999), rng.integers(0, 20, 10), np.full(30, 999), rng.integers(0, 20, 10)],
        "euribor3m": np.r_[np.full(160, 4.9), np.full(40, 1.1)],  # yes clearly lower
        "job": rng.choice(["admin.", "technician"], n),
        "y": y,
    })


def test_numerical_columns_excludes_target_and_categoricals(df):
    assert numerical_columns(df) == ["age", "duration", "pdays", "euribor3m"]


def test_summary_has_one_row_per_feature_and_all_columns(df):
    s = summarize_numerical(df)
    assert list(s.columns) == SUMMARY_COLUMNS
    assert list(s["feature"]) == ["age", "duration", "pdays", "euribor3m"]


def test_basic_stats_match_pandas(df):
    r = summarize_feature(df, "age")
    assert r["min"] == df["age"].min() and r["max"] == df["age"].max()
    assert r["median"] == pytest.approx(df["age"].median())
    assert r["n"] == len(df)


def test_sentinel_is_excluded_and_counted(df):
    r = summarize_feature(df, "pdays")
    assert r["n_sentinel"] == 180 and r["pct_sentinel"] == 90.0
    assert r["n"] == 20 and r["max"] < 999
    assert "sentinel_999" in r["flags"]


def test_target_direction_via_auc(df):
    assert summarize_feature(df, "duration")["auc_yes_vs_no"] == 1.0  # yes always longer
    assert summarize_feature(df, "euribor3m")["auc_yes_vs_no"] == 0.0  # yes always lower


def test_leakage_and_macro_flags(df):
    assert "leakage_post_call" in summarize_feature(df, "duration")["flags"]
    assert "macro_context" in summarize_feature(df, "euribor3m")["flags"]


def test_iqr_outliers_counted():
    d = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 100], "y": ["no"] * 9 + ["yes"]})
    r = summarize_feature(d, "x")
    assert r["n_outliers_iqr"] == 1 and r["pct_outliers_iqr"] == 10.0


def test_bad_target_raises(df):
    with pytest.raises(ValueError, match="Unexpected"):
        summarize_feature(df.assign(y="maybe"), "age")
    with pytest.raises(ValueError, match="not found"):
        summarize_feature(df.drop(columns="y"), "age")


def test_yes_rate_by_bin_sums_to_n(df):
    b = yes_rate_by_quantile_bin(df, "duration", q=4)
    assert b["n"].sum() == len(df)
    assert b["yes_rate"].iloc[-1] > b["yes_rate"].iloc[0]


def test_main_end_to_end(tmp_path, df):
    data = tmp_path / "bank.csv"
    df.to_csv(data, sep=";", index=False)
    figs, table = tmp_path / "figs", tmp_path / "t.csv"
    s = main(["--data", str(data), "--fig-dir", str(figs), "--table", str(table)])
    for f in ["age", "duration", "pdays", "euribor3m", "overview", "target_separation"]:
        png = figs / f"{f}.png"
        assert png.exists() and png.read_bytes()[:4] == b"\x89PNG"
    assert len(pd.read_csv(table)) == len(s) == 4
