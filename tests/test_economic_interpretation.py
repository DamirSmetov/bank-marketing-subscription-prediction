"""Tests for DA-08 (src/analysis/economic_interpretation.py). Synthetic data only — no raw data needed in CI."""
import numpy as np
import pandas as pd
import pytest

from src.analysis.economic_analysis import add_helpers
from src.analysis.economic_interpretation import (
    composition_by_year,
    main,
    mix_expected,
    mix_shift,
    period_effects,
    period_level_association,
)

MONTHS_2Y = ["may", "jun", "jul", "aug", "nov", "mar", "apr", "may", "jun", "jul", "aug", "nov"]


def _synthetic(mix_driven: bool, n_per_month: int = 150, seed: int = 0) -> pd.DataFrame:
    """Two derived years. The yes-rate depends only on `contact`.

    mix_driven=True:  year 2 calls far more `cellular` clients -> the rise is pure composition.
    mix_driven=False: same mix in both years, but every client converts more in year 2 -> pure period effect.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for k, m in enumerate(MONTHS_2Y):
        year2 = k >= 6
        p_cell = (0.9 if year2 else 0.1) if mix_driven else 0.5
        for _ in range(n_per_month):
            cell = rng.random() < p_cell
            rate = (0.4 if cell else 0.04) if (mix_driven or not year2) else (0.7 if cell else 0.3)
            if not mix_driven and not year2:
                rate = 0.2 if cell else 0.02
            level = 5 - 0.4 * k
            rows.append({
                "age": int(rng.integers(25, 60)), "job": rng.choice(["admin.", "technician"]),
                "marital": "married", "education": "high.school", "default": "no", "housing": "yes",
                "loan": "no", "contact": "cellular" if cell else "telephone", "month": m,
                "day_of_week": rng.choice(["mon", "fri"]), "duration": 100, "campaign": int(rng.integers(1, 4)),
                "pdays": 999, "previous": 0, "poutcome": "nonexistent",
                "emp.var.rate": level, "cons.price.idx": 93 + 0.1 * level, "cons.conf.idx": -40 + (k % 3),
                "euribor3m": level + rng.normal(0, 0.01), "nr.employed": 5000 + 40 * level,
                "y": "yes" if rng.random() < rate else "no",
            })
    return add_helpers(pd.DataFrame(rows))


def test_mix_model_reproduces_reference_year_rate():
    df = _synthetic(mix_driven=True)
    exp = mix_expected(df, 2008)
    ref = df["year"] == 2008
    assert exp[ref].mean() == pytest.approx(df.loc[ref, "y_bin"].mean(), abs=0.01)
    assert exp.between(0, 1).all()


def test_composition_detects_pure_mix_shift():
    years = composition_by_year(_synthetic(mix_driven=True), reference_years=(2008,))
    row = years[years["year"] == 2009].iloc[0]
    assert row["share_explained_by_mix"] > 0.7
    assert abs(row["gap_pp"]) < 6


def test_composition_detects_pure_period_effect():
    years = composition_by_year(_synthetic(mix_driven=False), reference_years=(2008,))
    row = years[years["year"] == 2009].iloc[0]
    assert abs(row["share_explained_by_mix"]) < 0.2
    assert row["gap_pp"] > 20 and row["log_odds_gap"] > 1


def test_reference_year_needs_both_classes():
    df = _synthetic(mix_driven=True)
    df.loc[df["year"] == 2008, "y_bin"] = 0
    with pytest.raises(ValueError, match="both classes"):
        mix_expected(df, 2008)


def test_period_effects_one_row_per_period():
    df = _synthetic(mix_driven=False)
    p = period_effects(df, reference_year=2008)
    assert len(p) == df["period"].nunique()
    assert p["n"].sum() == len(df)
    assert p["time_order"].is_monotonic_increasing
    assert {"log_odds_gap", "observed_pct", "mix_expected_pct", "euribor3m"} <= set(p.columns)


def test_period_level_association_includes_calendar_placebo():
    p = period_effects(_synthetic(mix_driven=False), reference_year=2008)
    a = period_level_association(p, min_n=1, n_boot=50)
    assert set(a["feature"]) >= {"euribor3m", "time_order"}
    r = a[(a["feature"] == "euribor3m") & (a["target"] == "observed_pct")].iloc[0]
    # euribor falls over time and the rate rises -> negative, and as strong as the calendar
    cal = a[(a["feature"] == "time_order") & (a["target"] == "observed_pct")].iloc[0]
    assert r["rho"] < 0 and r["rho"] == pytest.approx(-cal["rho"], abs=0.05)
    assert r["n_periods"] == len(p)


def test_mix_shift_shares():
    m = mix_shift(_synthetic(mix_driven=True))
    assert m.loc["contact = cellular", 2009] > m.loc["contact = cellular", 2008] + 50
    assert m.loc["calls"].sum() == len(MONTHS_2Y) * 150


def test_main_writes_outputs(tmp_path):
    raw = _synthetic(mix_driven=True).drop(columns=["y_bin", "year", "period", "time_index", "pdays_recorded"])
    csv = tmp_path / "bank.csv"
    raw.to_csv(csv, sep=";", index=False)
    out = main(["--data", str(csv), "--fig", str(tmp_path / "f.png"), "--tables-dir", str(tmp_path)])
    for name in ("economic_interpretation_years.csv", "economic_interpretation_periods.csv",
                 "economic_interpretation_mix.csv", "economic_interpretation_period_assoc.csv", "f.png"):
        assert (tmp_path / name).exists()
    assert set(out) == {"years", "periods", "association", "mix"}
