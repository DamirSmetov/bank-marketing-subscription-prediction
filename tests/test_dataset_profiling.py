import pandas as pd
import pytest

from src.analysis.dataset_profiling import (
    PROFILE_COLUMNS, build_profile, dataset_summary, main, render_findings,
)


@pytest.fixture
def df():
    return pd.DataFrame({
        "age": [30, 40, 50, 60, 30, 30],
        "job": ["admin.", "unknown", "admin.", "tech", "admin.", "admin."],
        "pdays": [999, 999, 5, 999, 999, 999],
        "duration": [100, 200, 300, 400, 100, 100],
        "euribor3m": [1.1, 1.1, 4.8, 4.8, 1.1, 1.1],
        "const": [1] * 6,
        "y": ["no", "no", "yes", "no", "no", "no"],
    })


def test_profile_covers_all_columns(df):
    p = build_profile(df)
    assert list(p.columns) == PROFILE_COLUMNS
    assert p["column"].tolist() == list(df.columns)


def test_unknown_and_sentinel_counts(df):
    p = build_profile(df).set_index("column")
    assert p.loc["job", "n_unknown"] == 1
    assert p.loc["pdays", "n_sentinel"] == 5
    assert p.loc["pdays", "pct_sentinel"] == pytest.approx(83.333, abs=1e-3)
    assert p.loc["age", "n_unknown"] == 0


def test_flags(df):
    p = build_profile(df).set_index("column")
    assert "constant" in p.loc["const", "flags"]
    assert "leakage_for_pre_call_model" in p.loc["duration", "flags"]
    assert "target" in p.loc["y", "flags"]
    assert "macro_context" in p.loc["euribor3m", "flags"]


def test_summary(df):
    s = dataset_summary(df)
    assert (s["n_rows"], s["n_cols"]) == (6, 7)
    assert s["n_duplicates"] == 2  # rows 0,4,5 are identical -> 2 repeats
    assert s["target_pos_rate"] == pytest.approx(16.67)


def test_main_writes_deliverables(df, tmp_path):
    src = tmp_path / "in.csv"
    df.to_csv(src, sep=";", index=False)
    main(["--input", str(src), "--tables-dir", str(tmp_path / "t"), "--findings-dir", str(tmp_path / "f")])
    out = pd.read_csv(tmp_path / "t" / "dataset_profile.csv")
    assert len(out) == df.shape[1]
    md = (tmp_path / "f" / "dataset_profile.md").read_text()
    assert "leakage" in md and "pdays" in md


def test_render_is_deterministic(df):
    p = build_profile(df)
    assert render_findings(df, p, "x.csv") == render_findings(df, p, "x.csv")
