"""Tests for DA-05 (src/analysis/categorical_eda.py). Synthetic data only — no raw data needed in CI."""
import numpy as np
import pandas as pd
import pytest

from src.analysis.categorical_eda import (
    LEVEL_COLUMNS,
    SUMMARY_COLUMNS,
    association,
    categorical_columns,
    level_table,
    main,
    summarize_categorical,
    wilson_ci,
)


@pytest.fixture
def df():
    # contact: cellular 600 (yes 120 = 20%), telephone 380 (yes 19 = 5%), unknown 20 (yes 1 = 5%)
    contact = ["cellular"] * 600 + ["telephone"] * 380 + ["unknown"] * 20
    y = (["yes"] * 120 + ["no"] * 480) + (["yes"] * 19 + ["no"] * 361) + (["yes"] * 1 + ["no"] * 19)
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        "age": rng.integers(20, 60, 1000),
        "contact": contact,
        "noise": rng.choice(["a", "b"], 1000),
        "day_of_week": rng.choice(["fri", "mon", "thu", "tue", "wed"], 1000),
        "y": y,
    })


def test_categorical_columns_excludes_numeric_and_target(df):
    assert categorical_columns(df) == ["contact", "noise", "day_of_week"]


def test_level_counts_rates_and_lift(df):
    t = level_table(df, "contact").set_index("level")
    assert list(t.columns) == LEVEL_COLUMNS[:1] + LEVEL_COLUMNS[2:]
    assert t.loc["cellular", "count"] == 600 and t.loc["cellular", "share_pct"] == 60.0
    assert t.loc["cellular", "yes_rate_pct"] == 20.0
    assert t.loc["cellular", "lift"] == pytest.approx(20.0 / 14.0, abs=0.01)  # base = 140/1000
    assert t["count"].sum() == len(df)


def test_unknown_and_rare_flags(df):
    t = level_table(df, "contact").set_index("level")
    assert bool(t.loc["unknown", "is_unknown"]) and bool(t.loc["unknown", "is_rare"])  # 20 rows < 100
    assert not t.loc["cellular", "is_rare"]


def test_ci_contains_rate_and_is_bounded(df):
    t = level_table(df, "contact")
    assert (t["ci_low_pct"] <= t["yes_rate_pct"]).all() and (t["yes_rate_pct"] <= t["ci_high_pct"]).all()
    assert (t["ci_low_pct"] >= 0).all() and (t["ci_high_pct"] <= 100).all()


def test_wilson_known_value():
    lo, hi = wilson_ci(0, 3)
    assert lo == 0 and hi == pytest.approx(0.5615, abs=1e-3)


def test_natural_order_for_weekdays(df):
    assert list(level_table(df, "day_of_week")["level"]) == ["mon", "tue", "wed", "thu", "fri"]


def test_association_strong_vs_noise(df):
    strong = association(df, "contact")
    weak = association(df, "noise")
    assert strong["chi2_p"] < 1e-6 and strong["cramers_v"] > weak["cramers_v"]
    assert 0 <= weak["cramers_v"] <= 1


def test_association_single_level_is_zero():
    d = pd.DataFrame({"c": ["a"] * 5, "y": ["yes", "no", "no", "no", "no"]})
    assert association(d, "c")["cramers_v"] == 0.0


def test_summary_columns_and_sorting(df):
    levels, summ = summarize_categorical(df)
    assert list(summ.columns) == SUMMARY_COLUMNS
    assert summ["feature"].iloc[0] == "contact"  # strongest association first
    assert set(levels["feature"]) == {"contact", "noise", "day_of_week"}


def test_bad_target_raises(df):
    with pytest.raises(ValueError, match="Unexpected"):
        level_table(df.assign(y="maybe"), "contact")


def test_main_end_to_end(tmp_path, df):
    data = tmp_path / "bank.csv"
    df.to_csv(data, sep=";", index=False)
    figs = tmp_path / "figs"
    lv, sm = main(["--data", str(data), "--fig-dir", str(figs),
                   "--levels-table", str(tmp_path / "l.csv"), "--summary-table", str(tmp_path / "s.csv")])
    for f in ["contact", "noise", "day_of_week", "association_overview"]:
        assert (figs / f"{f}.png").read_bytes()[:4] == b"\x89PNG"
    assert len(pd.read_csv(tmp_path / "l.csv")) == len(lv)
    assert len(pd.read_csv(tmp_path / "s.csv")) == len(sm) == 3
