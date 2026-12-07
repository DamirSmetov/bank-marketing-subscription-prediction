"""Tests for DA-09 (src/analysis/statistical_analysis.py). Synthetic data only — no raw data needed in CI."""
import numpy as np
import pandas as pd
import pytest

from src.analysis.statistical_analysis import (
    auc_with_ci,
    benjamini_hochberg,
    breslow_day,
    holm,
    main,
    mantel_haenszel,
    newcombe_rd_ci,
    odds_ratio_ci,
    run_tests,
    standardised_rd,
    van_elteren,
)


# --------------------------------------------------------------------------- small exact checks
def test_newcombe_ci_contains_difference_and_is_ordered():
    d, lo, hi = newcombe_rd_ci(30, 100, 10, 100)
    assert d == pytest.approx(0.2)
    assert lo < d < hi
    assert lo == pytest.approx(0.0900, abs=1e-3) and hi == pytest.approx(0.3058, abs=1e-3)  # hand-computed from Wilson limits


def test_odds_ratio_and_zero_cell_correction():
    or_, lo, hi = odds_ratio_ci(20, 80, 10, 90)
    assert or_ == pytest.approx(2.25)
    assert lo < or_ < hi
    or0, lo0, hi0 = odds_ratio_ci(0, 50, 5, 45)
    assert np.isfinite([or0, lo0, hi0]).all() and or0 < 1


def test_mantel_haenszel_single_stratum_equals_crude_or():
    mh = mantel_haenszel([(20, 80, 10, 90)])
    assert mh["mh_or"] == pytest.approx(2.25)
    assert mh["cmh_p"] < 0.05


def test_mantel_haenszel_removes_simpson_confounding():
    # Inside each stratum OR = 1, but the group is concentrated in the high-rate stratum.
    tables = [(5, 95, 45, 855), (450, 450, 50, 50)]
    crude = odds_ratio_ci(455, 545, 95, 905)[0]
    mh = mantel_haenszel(tables)
    assert crude > 5
    assert mh["mh_or"] == pytest.approx(1.0, abs=1e-9)
    assert mh["cmh_p"] > 0.5


def test_mantel_haenszel_skips_empty_strata():
    mh = mantel_haenszel([(0, 0, 10, 90), (20, 80, 10, 90)])
    assert mh["strata_used"] == 1


def test_breslow_day_detects_heterogeneity():
    same = [(20, 80, 10, 90), (40, 60, 25, 75)]
    diff = [(20, 80, 10, 90), (10, 90, 30, 70)]
    assert breslow_day(same, mantel_haenszel(same)["mh_or"])[1] > 0.05
    assert breslow_day(diff, mantel_haenszel(diff)["mh_or"])[1] < 0.01


def test_holm_and_bh():
    p = pd.Series([0.01, 0.04, 0.03, np.nan])
    h = holm(p)
    assert h.tolist()[:3] == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(h.iloc[3])
    b = benjamini_hochberg(p)
    assert b.tolist()[:3] == pytest.approx([0.03, 0.04, 0.04])
    assert (h.dropna() >= b.dropna()).all()


def test_auc_with_ci_perfect_and_null():
    y = np.array([0] * 50 + [1] * 50)
    auc, lo, hi, p = auc_with_ci(np.arange(100.0), y)
    assert auc == pytest.approx(1.0) and p < 1e-10
    rng = np.random.default_rng(0)
    auc0, lo0, hi0, p0 = auc_with_ci(rng.normal(size=2000), rng.integers(0, 2, 2000))
    assert lo0 < 0.5 < hi0


def test_van_elteren_removes_between_stratum_effect():
    # x is higher in stratum B, and stratum B has more yes, but inside each stratum x is unrelated to y.
    rng = np.random.default_rng(1)
    n = 2000
    s = pd.Series(np.repeat(["A", "B"], n))
    x = pd.Series(np.r_[rng.normal(0, 1, n), rng.normal(3, 1, n)])
    y = pd.Series(np.r_[rng.random(n) < 0.05, rng.random(n) < 0.5].astype(int))
    raw_auc = auc_with_ci(x.to_numpy(), y.to_numpy())[0]
    p, auc_within = van_elteren(x, y, s)
    assert raw_auc > 0.7
    assert auc_within == pytest.approx(0.5, abs=0.05) and p > 0.01


# --------------------------------------------------------------------------- end to end
def _synthetic(seed: int = 0, n: int = 3000) -> pd.DataFrame:
    """Three derived years with rising yes-rates. `poutcome = success` truly helps inside each year;
    `housing` is pure noise; retired clients are called mostly in the high-rate year (pure mix effect)."""
    rng = np.random.default_rng(seed)
    blocks = [("may", 2008, 0.05), ("mar", 2009, 0.2), ("feb", 2010, 0.5)]
    rows = []
    for k, (_, _, base) in enumerate(blocks):
        months = ["may", "jun"] if k == 0 else (["mar", "apr"] if k == 1 else ["jan", "feb"])
        for i in range(n):
            success = rng.random() < 0.1
            retired = rng.random() < (0.02 if k == 0 else 0.3)
            p = min(base * (3 if success else 1), 0.95)
            rows.append({
                "age": int(rng.integers(25, 80)) if retired else int(rng.integers(18, 59)),
                "job": "retired" if retired else rng.choice(["admin.", "blue-collar", "student"]),
                "marital": "married", "education": rng.choice(["university.degree", "high.school"]),
                "default": rng.choice(["no", "unknown"]), "housing": rng.choice(["yes", "no"]),
                "loan": rng.choice(["yes", "no"]), "contact": rng.choice(["cellular", "telephone"]),
                "month": months[i * 2 // n], "day_of_week": rng.choice(["mon", "tue", "fri"]),
                "duration": 100, "campaign": int(rng.integers(1, 9)),
                "pdays": 999, "previous": int(success) + int(rng.random() < 0.1),
                "poutcome": "success" if success else rng.choice(["nonexistent", "failure"], p=[0.8, 0.2]),
                "emp.var.rate": 1.0 - k, "cons.price.idx": 93.0, "cons.conf.idx": -40.0,
                "euribor3m": 5.0 - 2 * k, "nr.employed": 5200.0 - 100 * k,
                "y": "yes" if rng.random() < p else "no",
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def results():
    from src.analysis.economic_analysis import add_helpers
    return run_tests(add_helpers(_synthetic()))


def test_run_tests_shapes(results):
    res, by_year = results
    assert res["relationship"].is_unique
    assert {"p_raw_holm", "p_year_adj_bh", "mh_or", "verdict", "effect_varies_by_year"} <= set(res.columns)
    assert set(by_year["year"]) == {2008, 2009, 2010}
    assert (res[["p_raw_holm", "p_raw"]].dropna().pipe(lambda d: d["p_raw_holm"] >= d["p_raw"])).all()


def test_true_effect_survives_and_noise_does_not(results):
    res = results[0].set_index("relationship")
    assert res.loc["poutcome = success vs other", "verdict"] == "holds after year adjustment"
    assert res.loc["poutcome = success vs other", "mh_or"] > 2
    assert res.loc["housing = yes vs no (expected weak)", "p_year_adj_holm"] > 0.05


def test_mix_only_effect_is_flagged(results):
    res = results[0].set_index("relationship")
    row = res.loc["job = retired vs other"]
    assert row["odds_ratio"] > 1.4  # looks strong raw (retired called in high-rate years)
    assert row["mh_or"] == pytest.approx(1.0, abs=0.25)
    assert row["verdict"] in {"only raw — explained by year mix", "no evidence"}


def test_macro_row_level_marked_invalid(results):
    res = results[0].set_index("relationship")
    assert res.loc["euribor3m (row-level, invalid)", "verdict"].startswith("row-level test not valid")


def test_standardised_rd_zero_without_within_year_effect():
    from src.analysis.economic_analysis import add_helpers
    df = add_helpers(_synthetic(seed=3))
    g, r = df["housing"] == "yes", df["housing"] == "no"
    assert abs(standardised_rd(df, g, r)) < 3


def test_main_writes_outputs(tmp_path):
    csv = tmp_path / "bank.csv"
    _synthetic(n=600).to_csv(csv, sep=";", index=False)
    out = main(["--data", str(csv), "--fig", str(tmp_path / "f.png"), "--tables-dir", str(tmp_path)])
    for name in ("statistical_tests.csv", "statistical_tests_by_year.csv", "f.png"):
        assert (tmp_path / name).exists()
    assert set(out) == {"results", "by_year"}
