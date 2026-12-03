"""Tests for DA-02 (src/analysis/target_distribution.py). Synthetic data only — no raw data needed in CI."""
import json

import pandas as pd
import pytest

from src.analysis.target_distribution import (
    compute_target_distribution,
    load_data,
    main,
    plot_target_distribution,
)


@pytest.fixture
def df_small():
    # 8 "no", 2 "yes" -> 20% positive, ratio 4:1
    return pd.DataFrame({"age": range(10), "y": ["no"] * 8 + ["yes"] * 2})


def test_counts_and_percentages(df_small):
    d = compute_target_distribution(df_small)
    assert (d.n_total, d.n_positive, d.n_negative) == (10, 2, 8)
    assert d.pct_positive == 20.0 and d.pct_negative == 80.0
    assert d.pct_positive + d.pct_negative == pytest.approx(100.0)
    assert d.imbalance_ratio == 4.0
    assert d.majority_baseline_accuracy == 0.8


def test_labels_are_normalised():
    df = pd.DataFrame({"y": [" Yes", "NO ", "no", "yes"]})
    d = compute_target_distribution(df)
    assert d.n_positive == 2 and d.n_negative == 2


def test_missing_target_column_raises():
    with pytest.raises(ValueError, match="not found"):
        compute_target_distribution(pd.DataFrame({"a": [1]}))


def test_unexpected_label_raises():
    with pytest.raises(ValueError, match="Unexpected"):
        compute_target_distribution(pd.DataFrame({"y": ["yes", "no", "maybe"]}))


def test_null_target_raises():
    with pytest.raises(ValueError, match="missing"):
        compute_target_distribution(pd.DataFrame({"y": ["yes", None]}))


def test_no_positives_gives_inf_ratio():
    d = compute_target_distribution(pd.DataFrame({"y": ["no", "no"]}))
    assert d.n_positive == 0 and d.imbalance_ratio == float("inf")


@pytest.mark.parametrize("sep", [";", ","])
def test_load_data_autodetects_separator(tmp_path, df_small, sep):
    p = tmp_path / "d.csv"
    df_small.to_csv(p, sep=sep, index=False)
    out = load_data(p)
    assert list(out.columns) == ["age", "y"] and len(out) == 10


def test_plot_writes_png(tmp_path, df_small):
    out = plot_target_distribution(compute_target_distribution(df_small), tmp_path / "f" / "t.png")
    assert out.exists() and out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_main_end_to_end(tmp_path, df_small):
    data = tmp_path / "bank.csv"
    df_small.to_csv(data, sep=";", index=False)
    fig, summ = tmp_path / "fig.png", tmp_path / "summary.json"
    d = main(["--data", str(data), "--fig", str(fig), "--summary", str(summ)])
    assert fig.exists()
    assert json.loads(summ.read_text())["n_positive"] == d.n_positive == 2
