"""Tests for src/analysis/time_utils.py."""
import pandas as pd
import pytest

from src.analysis.time_utils import derive_period, derive_year


def test_year_increments_when_month_goes_back():
    df = pd.DataFrame({"month": ["may", "may", "dec", "mar", "nov", "mar"]})
    assert derive_year(df).tolist() == [2008, 2008, 2008, 2009, 2009, 2010]


def test_period_labels():
    df = pd.DataFrame({"month": ["may", "dec", "mar"]})
    assert derive_period(df).tolist() == ["2008-05", "2008-12", "2009-03"]


def test_bad_month_raises():
    with pytest.raises(ValueError, match="Unexpected month"):
        derive_year(pd.DataFrame({"month": ["may", "maybe"]}))


def test_missing_month_column_raises():
    with pytest.raises(ValueError, match="not found"):
        derive_year(pd.DataFrame({"x": [1]}))
