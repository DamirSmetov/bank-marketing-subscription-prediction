"""Helpers for the implicit time order of `bank-additional-full.csv`.

The file has no year column, but rows are sorted by contact date
(May 2008 -> Nov 2010). Each time the month sequence goes *backwards*
(e.g. `dec` -> `mar`) a new year starts. This recovers the year boundaries
used in DA-02/DA-03 (rows 27,690 and 39,130) without hard-coding them.

`year` and `period` are analysis helpers only — they are NOT model features.
"""
from __future__ import annotations

import pandas as pd

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MONTH_NUM = {m: i + 1 for i, m in enumerate(MONTHS)}


def derive_year(df: pd.DataFrame, start_year: int = 2008, month_col: str = "month") -> pd.Series:
    """Year for each row, assuming rows are in date order."""
    if month_col not in df.columns:
        raise ValueError(f"Column '{month_col}' not found.")
    m = df[month_col].astype(str).str.strip().str.lower()
    bad = set(m.unique()) - set(MONTHS)
    if bad:
        raise ValueError(f"Unexpected month labels: {sorted(bad)}")
    num = m.map(MONTH_NUM).to_numpy()
    year = [start_year]
    for prev, cur in zip(num[:-1], num[1:]):
        year.append(year[-1] + (1 if cur < prev else 0))
    return pd.Series(year, index=df.index, name="year")


def derive_period(df: pd.DataFrame, start_year: int = 2008, month_col: str = "month") -> pd.Series:
    """'YYYY-MM' label for each row (derived year + month)."""
    year = derive_year(df, start_year, month_col)
    mm = df[month_col].astype(str).str.strip().str.lower().map(MONTH_NUM)
    return (year.astype(str) + "-" + mm.map("{:02d}".format)).rename("period")
