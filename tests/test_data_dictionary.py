"""Tests for DA-03: docs/data_dictionary.md must document every column and flag `duration` as leakage."""
import re
from pathlib import Path

import pytest

DICT_PATH = Path(__file__).resolve().parents[1] / "docs" / "data_dictionary.md"

# Schema of bank-additional-full.csv (UCI Bank Marketing), in file order.
EXPECTED_COLUMNS = [
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "duration", "campaign", "pdays",
    "previous", "poutcome", "emp.var.rate", "cons.price.idx", "cons.conf.idx",
    "euribor3m", "nr.employed", "y",
]
REQUIRED_FIELDS = ["**Type:**", "**Meaning:**", "**Pre-call?**"]


@pytest.fixture(scope="module")
def text():
    return DICT_PATH.read_text(encoding="utf-8")


def _section(text: str, col: str) -> str:
    m = re.search(rf"^### `{re.escape(col)}`.*?(?=^### |^## |\Z)", text, flags=re.M | re.S)
    assert m, f"No '### `{col}`' section in data dictionary"
    return m.group(0)


def _summary_rows(text: str) -> dict:
    rows = {}
    for line in text.splitlines():
        m = re.match(r"^\|\s*\d+\s*\|\s*`([^`]+)`\s*\|(.*)$", line)
        if m:
            rows[m.group(1)] = m.group(2)
    return rows


def test_summary_table_lists_exactly_the_schema(text):
    assert list(_summary_rows(text)) == EXPECTED_COLUMNS


@pytest.mark.parametrize("col", EXPECTED_COLUMNS)
def test_every_column_has_full_section(text, col):
    sec = _section(text, col)
    for field in REQUIRED_FIELDS:
        assert field in sec, f"`{col}` section missing {field}"
    assert "**Special values:**" in sec, f"`{col}` section missing **Special values:**"


def test_duration_flagged_as_leakage(text):
    assert "LEAKAGE" in _summary_rows(text)["duration"]
    sec = _section(text, "duration")
    assert "**No" in sec and "post-call" in sec.lower()


def test_only_duration_is_leakage(text):
    flagged = [c for c, row in _summary_rows(text).items() if "LEAKAGE" in row]
    assert flagged == ["duration"]


def test_matches_real_header_if_data_present():
    """Optional: when the raw file exists locally, compare against its real header."""
    raw = Path(__file__).resolve().parents[1] / "data" / "raw" / "bank-additional-full.csv"
    if not raw.exists():
        pytest.skip("raw data not available (expected in CI)")
    header = raw.read_text(encoding="utf-8").splitlines()[0]
    cols = [c.strip().strip('"') for c in header.split(";")]
    assert cols == EXPECTED_COLUMNS
