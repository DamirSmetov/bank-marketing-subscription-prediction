"""Tests for DA-10 (src/analysis/economic_feature_comparison.py). Synthetic data only — no raw data needed in CI."""
import numpy as np
import pandas as pd
import pytest

from src.analysis.economic_feature_comparison import (
    MACRO,
    Fold,
    calendar_placebo,
    list_overlap,
    monthly_euribor,
    paired_bootstrap,
    plot_comparison,
    ranking_metrics,
    run_comparison,
    top_k_metrics,
    within_group_auc,
)


def test_top_k_metrics_ties_follow_row_order():
    y = np.array([0, 1, 1, 0, 0])
    s = np.array([0.9, 0.9, 0.2, 0.1, 0.1])
    m = top_k_metrics(y, s, 2)
    assert m["hits_at_k"] == 1 and m["precision_at_k"] == 0.5
    assert m["lift_at_k"] == pytest.approx(0.5 / 0.4)
    assert m["recall_at_k"] == 0.5


def test_ranking_metrics_perfect_score():
    y = np.array([0] * 90 + [1] * 10)
    m = ranking_metrics(y, y.astype(float))
    assert m["average_precision"] == pytest.approx(1.0) and m["roc_auc"] == pytest.approx(1.0)
    assert m["top10_k"] == 10 and m["precision_top10"] == 1.0 and m["lift_top10"] == pytest.approx(10)


def test_within_group_auc_ignores_between_group_signal():
    # The score only says which group a row is in; inside each group it is noise.
    rng = np.random.default_rng(0)
    g = pd.Series(np.repeat(["a", "b"], 500))
    y = pd.Series(np.r_[rng.random(500) < 0.05, rng.random(500) < 0.5].astype(int))
    s = pd.Series(np.r_[np.zeros(500), np.ones(500)] + rng.normal(0, 0.01, 1000))
    auc, used = within_group_auc(y, s, g)
    assert used == 2
    assert auc == pytest.approx(0.5, abs=0.07)


def test_within_group_auc_skips_single_class_and_small_groups():
    y = pd.Series([0] * 40 + [0, 1] * 20 + [1] * 5)
    s = pd.Series(np.arange(len(y), dtype=float))
    g = pd.Series(["a"] * 40 + ["b"] * 40 + ["c"] * 5)
    auc, used = within_group_auc(y, s, g)
    assert used == 1


def test_paired_bootstrap_zero_for_identical_scores_and_positive_for_better():
    rng = np.random.default_rng(1)
    y = (rng.random(800) < 0.2).astype(int)
    noise = rng.random(800)
    out = paired_bootstrap(y, noise, noise, n_boot=100)
    assert out["delta_ap"] == 0 and out["delta_ap_low"] == 0 and out["delta_ap_high"] == 0
    better = y + rng.normal(0, 0.5, 800)
    out2 = paired_bootstrap(y, noise, better, n_boot=100)
    assert out2["delta_ap_low"] > 0


def test_list_overlap():
    a = np.arange(100.0)
    assert list_overlap(a, a) == 1.0
    assert list_overlap(a, -a) == 0.0


def _frame(n=1200, seed=0):
    """Raw-format rows (no duration, no y) over 2008-05 .. 2009-04, with a period series."""
    rng = np.random.default_rng(seed)
    periods = ["2008-05", "2008-06", "2008-07", "2009-03", "2009-04"]
    per = pd.Series(np.sort(rng.choice(periods, n)), name="period")
    late = per.str.startswith("2009").to_numpy()
    month = per.map({"2008-05": "may", "2008-06": "jun", "2008-07": "jul", "2009-03": "mar", "2009-04": "apr"})
    X = pd.DataFrame({
        "age": rng.integers(18, 90, n), "job": rng.choice(["admin.", "retired", "student"], n),
        "marital": rng.choice(["married", "single"], n), "education": rng.choice(["high.school", "university.degree"], n),
        "default": rng.choice(["no", "unknown"], n), "housing": rng.choice(["yes", "no"], n),
        "loan": rng.choice(["yes", "no"], n), "contact": rng.choice(["cellular", "telephone"], n),
        "month": month.to_numpy(), "day_of_week": rng.choice(["mon", "fri"], n),
        "campaign": rng.integers(1, 6, n), "pdays": np.full(n, 999), "previous": rng.integers(0, 2, n),
        "poutcome": rng.choice(["nonexistent", "failure", "success"], n, p=[0.85, 0.1, 0.05]),
        "emp.var.rate": np.where(late, -1.8, 1.4), "cons.price.idx": np.where(late, 92.9, 93.9),
        "cons.conf.idx": np.where(late, -46.0, -40.0), "euribor3m": np.where(late, 1.3, 4.9) + rng.normal(0, 0.01, n),
        "nr.employed": np.where(late, 5099.1, 5228.1),
    })
    y = pd.Series((rng.random(n) < np.where(late, 0.4, 0.05)).astype(int), name="y")
    return X, y, per


def test_calendar_placebo_and_monthly_euribor():
    X, _, per = _frame(300)
    P = calendar_placebo(X, per)
    assert list(P.columns) == list(X.columns)
    for c in MACRO:
        assert P.loc[per == "2008-05", c].eq(0).all() and P.loc[per == "2009-04", c].eq(11).all()
    M = monthly_euribor(X, per)
    assert M.groupby(per)["euribor3m"].nunique().max() == 1
    assert X.groupby(per)["euribor3m"].nunique().max() > 1
    assert M.drop(columns="euribor3m").equals(X.drop(columns="euribor3m"))


@pytest.fixture(scope="module")
def comparison():
    X, y, per = _frame()
    ids = np.random.default_rng(2).permutation(len(X))
    tr, te = np.sort(ids[:900]), np.sort(ids[900:])
    cut = 900
    folds = [
        Fold("random", "test", X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], per.iloc[tr], per.iloc[te]),
        Fold("time 75%→100%", "next period", X.iloc[:cut], y.iloc[:cut], X.iloc[cut:], y.iloc[cut:],
             per.iloc[:cut], per.iloc[cut:]),
    ]
    return run_comparison(folds, models=["Logistic Regression"], n_boot=50)


def test_run_comparison_outputs(comparison):
    m = comparison["metrics"]
    assert set(m["variant"]) == {"without macro", "with macro", "calendar placebo", "with macro, monthly euribor"}
    assert set(m.loc[m["split"] != "random", "variant"]) == {"without macro", "with macro"}
    rand = m[m["split"] == "random"]
    assert rand["eval_rows"].nunique() == 1 and rand["train_rows"].nunique() == 1  # aligned rows
    assert rand["hits_at_200"].notna().all()
    assert len(comparison["bootstrap"]) == 1
    assert set(comparison["within"]["variant"]) >= {"without macro", "calendar placebo"}
    lists = comparison["lists"]
    assert (lists.loc[lists["variant"] == "without macro", "jaccard_top10_vs_without_macro"] == 1).all()


def test_plot_comparison(comparison, tmp_path):
    out = plot_comparison(comparison["metrics"], tmp_path / "fig.png")
    assert out.exists() and out.stat().st_size > 0
