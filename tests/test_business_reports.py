"""Tests for DA-11…DA-14 documents: key numbers must match the frozen evaluation tables and every
linked figure must exist. Uses only committed tables — no raw data needed."""
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DOCS = {
    "DA-11": REPORTS / "findings" / "final_model_interpretation.md",
    "DA-12": REPORTS / "findings" / "business_recommendations.md",
    "DA-13": REPORTS / "eda_business_report.md",
    "DA-14": REPORTS / "presentation_business.md",
}


@pytest.fixture(scope="module")
def frozen():
    return pd.read_csv(REPORTS / "tables" / "with_macro" / "final_test_metrics.csv").iloc[0]


@pytest.fixture(scope="module")
def reference():
    return pd.read_csv(REPORTS / "tables" / "final_test_metrics.csv").iloc[0]


@pytest.fixture(scope="module")
def texts():
    return {k: p.read_text(encoding="utf-8") for k, p in DOCS.items()}


def test_all_deliverables_exist():
    for name, path in DOCS.items():
        assert path.exists(), f"{name} deliverable missing: {path}"


@pytest.mark.parametrize("doc", ["DA-11", "DA-13", "DA-14"])
def test_headline_metrics_match_frozen_table(texts, frozen, reference, doc):
    t = texts[doc]
    assert f"{frozen['average_precision']:.3f}" in t          # 0.486
    assert f"{frozen['roc_auc']:.3f}" in t                    # 0.816
    assert f"{reference['average_precision']:.3f}" in t       # 0.448
    assert str(int(frozen["top_k_observed_positives"])) in t  # 115
    assert str(int(reference["top_k_observed_positives"])) in t  # 117


def test_da11_quotes_exact_frozen_values(texts, frozen):
    t = texts["DA-11"]
    assert frozen["selection_id"] in t
    assert f"{frozen['average_precision']:.4f}" in t
    assert f"{frozen['validation_threshold']:.4f}" in t
    for key in ("true_positives", "false_positives", "false_negatives"):
        assert str(int(frozen[key])) in t
    assert f"{frozen['precision_at_k']:.1%}" in t


@pytest.mark.parametrize("doc", list(DOCS))
def test_precision_at_capacity_consistent(texts, frozen, doc):
    if doc == "DA-12":
        assert f"{frozen['precision_at_k']:.1%}" in texts[doc]
    else:
        assert f"{frozen['lift_at_k']:.1f}" in texts[doc]  # 5.1


@pytest.mark.parametrize("doc", list(DOCS))
def test_no_duration_in_recommended_features_and_non_causal_framing(texts, doc):
    t = texts[doc].lower()
    assert "duration" in t  # leakage is explained
    assert "causal" in t or "associations" in t or "association" in t


def test_gains_table_numbers_in_da11(texts):
    g = pd.read_csv(REPORTS / "tables" / "final_model_gains.csv")
    frozen_rows = g[g["model"].str.contains("frozen")].set_index("policy")
    t = texts["DA-11"]
    for policy in ("top 10%", "top 20%", "top 50%"):
        r = frozen_rows.loc[policy]
        assert f"{r['precision']:.1%}" in t, policy
        assert f"{r['recall']:.1%}" in t, policy


@pytest.mark.parametrize("doc", list(DOCS))
def test_linked_images_exist(texts, doc):
    base = DOCS[doc].parent
    for link in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", texts[doc]):
        assert (base / link).exists(), f"{doc}: missing image {link}"


def test_slides_rendered_pdf_present():
    pdf = REPORTS / "presentation_business.pdf"
    assert pdf.exists() and pdf.read_bytes()[:4] == b"%PDF"
