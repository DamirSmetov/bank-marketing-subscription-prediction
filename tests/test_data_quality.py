import pandas as pd
import pytest

from src.config import load_config
from src.data.quality import (
    build_report,
    column_summary,
    duplicate_check,
    iqr_outliers,
    pdays_consistency,
    range_check,
    rare_categories,
    run_quality_checks,
)


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def df(cfg):
    """Синтетические данные: 10 строк, в которых заложены известные проблемы."""
    n = 10
    data = {col: [1.0] * n for col in cfg["numerical"]}
    data.update({col: ["a"] * n for col in cfg["categorical"]})
    data["age"] = [30, 40, 50, 35, 45, 33, 41, 38, 120, 30]          # 120 — вне диапазона
    data["campaign"] = [1, 2, 1, 3, 1, 2, 1, 1, 1, 1]
    data["pdays"] = [999, 999, 5, 999, 999, 999, 3, 999, 999, 999]
    data["previous"] = [0, 1, 1, 0, 0, 0, 2, 0, 0, 0]                # строка 1: 999, но previous>0
    data["poutcome"] = ["nonexistent", "failure", "success", "nonexistent", "nonexistent",
                        "nonexistent", "success", "nonexistent", "nonexistent", "nonexistent"]
    data["job"] = ["unknown", "admin.", "unknown"] + ["admin."] * 7
    data["y"] = ["no"] * 8 + ["yes", "no"]
    out = pd.DataFrame(data)
    out.loc[9] = out.loc[0]  # строка 9 — полный дубликат строки 0
    return out


def test_column_summary_counts_unknown(df, cfg):
    s = column_summary(df, cfg).set_index("column")
    assert s.loc["job", "n_unknown"] == 3       # строки 0, 2 и дубликат 9
    assert s.loc["age", "n_unknown"] == 0       # unknown считается только в категориальных
    assert s.loc["y", "group"] == "target"


def test_duplicate_check(df):
    d = duplicate_check(df, "y")
    assert d["full_duplicates"] == 1
    assert d["conflicting_labels"] == 0
    assert d["duplicate_index"] == [0, 9]


def test_conflicting_labels(df):
    df.loc[9, "y"] = "yes"
    d = duplicate_check(df, "y")
    assert d["full_duplicates"] == 0
    assert d["conflicting_labels"] == 1


def test_range_check_finds_bad_age(df):
    r = range_check(df).set_index("column")
    assert r.loc["age", "n_out_of_range"] == 1
    assert r.loc["campaign", "n_out_of_range"] == 0


def test_pdays_consistency(df):
    p = pdays_consistency(df)
    assert p["pdays_999"] == 8
    assert p["pdays_999_but_previous_gt_0"] == 1
    assert p["nonexistent_matches_previous_0"] is True


def test_rare_categories(df, cfg):
    rare = rare_categories(df, cfg, share=0.25)  # в 10 строках: реже 2.5 раз
    assert ("poutcome", "failure") in set(zip(rare["column"], rare["value"]))


def test_iqr_outliers_ignores_pdays_flag(df, cfg):
    out = iqr_outliers(df, cfg).set_index("column")
    assert out.loc["pdays", "n_outliers"] == 0  # 999 не считается выбросом


def test_report_contains_sections(df, cfg):
    report = build_report(run_quality_checks(df, cfg))
    for section in ["Missing values", "Duplicates", "Value ranges", "Decisions"]:
        assert section in report
