"""Tests for DA-07 (src/analysis/customer_segments.py). Synthetic data only — no raw data needed in CI."""
import numpy as np
import pandas as pd
import pytest

from src.analysis.customer_segments import (
    SEGMENT_COLUMNS,
    add_segment_columns,
    all_segments,
    main,
    outreach_by_contact,
    rank_segments,
    segment_rates,
    year_adjusted_rates,
)


def _raw(seed=0):
    """Year 1 (may..aug): 5% yes, mostly segment A. Year 2 (mar..jun): 50% yes, mostly segment B.
    Inside each year A and B convert the same — so B's raw lead is pure year mix."""
    rng = np.random.default_rng(seed)
    rows = []
    for year_months, rate, share_b in [(["may", "jun", "jul", "aug"], 0.05, 0.1), (["mar", "apr", "may", "jun"], 0.5, 0.9)]:
        for m in year_months:
            for _ in range(150):
                rows.append({
                    "age": int(rng.integers(18, 80)), "job": "B" if rng.random() < share_b else "A",
                    "marital": "single", "education": "high.school", "default": rng.choice(["no", "unknown"]),
                    "housing": "yes", "loan": "no", "contact": rng.choice(["cellular", "telephone"]),
                    "month": m, "day_of_week": "mon", "campaign": int(rng.integers(1, 15)),
                    "pdays": 999, "previous": int(rng.integers(0, 3)), "poutcome": "nonexistent",
                    "y": "yes" if rng.random() < rate else "no",
                })
    return pd.DataFrame(rows)


@pytest.fixture
def df():
    return add_segment_columns(_raw())


def test_derived_columns(df):
    assert set(df["year"]) == {"2008", "2009"}
    assert set(df["age_band"]) <= {"<25", "25-29", "30-39", "40-49", "50-59", "60+"}
    assert set(df["campaign_band"]) <= {"1", "2", "3", "4-5", "6-10", "11+"}
    assert set(df["contacted_before"]) == {"yes", "no"}


def test_bad_target_raises():
    with pytest.raises(ValueError, match="Unexpected"):
        add_segment_columns(_raw().assign(y="maybe"))


def test_segment_rates_counts_and_flags(df):
    t = segment_rates(df, "job", min_n=10_000)
    assert list(t.columns) == SEGMENT_COLUMNS
    assert t["n"].sum() == len(df) and t["small"].all()
    assert ((t["ci_low_pct"] <= t["yes_rate_pct"]) & (t["yes_rate_pct"] <= t["ci_high_pct"])).all()


def test_two_way_segments(df):
    t = segment_rates(df, ["job", "year"])
    assert t["dimension"].iloc[0] == "job x year" and len(t) == 4


def test_year_adjustment_removes_mix_effect(df):
    raw = segment_rates(df, "job").set_index("segment")["yes_rate_pct"]
    adj = year_adjusted_rates(df, "job").set_index("segment")["year_adj_rate_pct"]
    assert raw["B"] - raw["A"] > 20           # big raw gap, only from year mix
    assert abs(adj["B"] - adj["A"]) < 8       # mostly gone after adjustment


def test_all_segments_fills_adjusted_for_one_way(df):
    s = all_segments(df)
    one = s[~s["dimension"].str.contains(" x ")]
    two = s[s["dimension"].str.contains(" x ")]
    assert one["year_adj_rate_pct"].notna().any() and two["year_adj_rate_pct"].isna().all()


def test_rank_segments_respects_min_n_and_excludes_month(df):
    top, bottom = rank_segments(all_segments(df), k=3, rank_min_n=200)
    assert (top["n"] >= 200).all() and (bottom["n"] >= 200).all()
    assert not top["dimension"].isin(["month", "year"]).any()
    assert top["yes_rate_pct"].iloc[0] >= bottom["yes_rate_pct"].iloc[0]


def test_outreach_cumulative_reaches_100(df):
    o = outreach_by_contact(df, cap=5)
    assert o["contacts_in_campaign"].iloc[-1] == "5+"
    assert o["cum_share_of_yes_pct"].iloc[-1] == 100.0 and o["cum_share_of_clients_pct"].iloc[-1] == 100.0
    assert o["n"].sum() == len(df)


def test_main_end_to_end(tmp_path):
    data = tmp_path / "bank.csv"
    _raw().to_csv(data, sep=";", index=False)
    out = main(["--data", str(data), "--fig-dir", str(tmp_path / "figs"), "--tables-dir", str(tmp_path / "t")])
    for f in ["top_bottom_segments", "age_band_x_contact", "campaign_x_contacted_before",
              "poutcome_x_contact", "outreach_by_contact"]:
        assert (tmp_path / "figs" / f"{f}.png").read_bytes()[:4] == b"\x89PNG"
    assert len(pd.read_csv(tmp_path / "t" / "customer_segments.csv")) == len(out["segments"])
