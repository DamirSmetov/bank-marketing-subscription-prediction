"""Tests for DA-11 (src/analysis/final_model_interpretation.py). Synthetic data only — no raw data needed in CI."""
import numpy as np
import pandas as pd
import pytest

from src.analysis import final_model_interpretation as fmi


def _preds(n=400, seed=0, selection="sel"):
    rng = np.random.default_rng(seed)
    actual = (rng.random(n) < 0.15).astype(int)
    score = np.clip(0.1 + 0.5 * actual + rng.normal(0, 0.2, n), 0.001, 0.999)
    return pd.DataFrame({"selection_id": selection, "row_id": np.arange(n), "period": "2008-05",
                         "actual": actual, "score": score})


def _frozen_row(preds, threshold=0.4, k=50):
    m = fmi.recompute_metrics(preds, threshold, k)
    return pd.Series({"selection_id": preds["selection_id"].iloc[0], "model": "M", "use_macro": False,
                      "test_size": len(preds), "validation_threshold": threshold, "k": k, **m})


def test_consistency_check_passes_on_own_metrics():
    p = _preds()
    fmi.check_consistency(p, _frozen_row(p))


def test_consistency_check_fails_when_frozen_table_differs():
    p = _preds()
    row = _frozen_row(p)
    row["true_positives"] += 1
    with pytest.raises(ValueError, match="true_positives"):
        fmi.check_consistency(p, row)
    row = _frozen_row(p)
    row["average_precision"] += 0.01
    with pytest.raises(ValueError, match="average_precision"):
        fmi.check_consistency(p, row)


def test_load_frozen_rejects_mismatched_selection(tmp_path):
    p = _preds(selection="a")
    row = _frozen_row(p)
    row["selection_id"] = "b"
    pd.DataFrame([row]).to_csv(tmp_path / "m.csv", index=False)
    p.to_csv(tmp_path / "p.csv", index=False)
    with pytest.raises(ValueError, match="do not match"):
        fmi.load_frozen(tmp_path / "m.csv", tmp_path / "p.csv")


def test_confusion_per_contacts_adds_up():
    p = _preds()
    c = fmi.confusion_per_contacts(p, 0.4, per=1000)
    assert c["calls_made"] == pytest.approx(c["subscriptions_found"] + c["wasted_calls"])
    assert c["subscribers_in_pool"] == pytest.approx(c["subscriptions_found"] + c["missed_subscribers"])
    total = c["calls_made"] + c["missed_subscribers"] + c["correctly_skipped"]
    assert total == pytest.approx(1000)


def test_gains_table_monotone_and_full_list_equals_base_rate():
    p = _preds()
    g = fmi.gains_table(p, shares=(0.1, 0.5, 1.0), k_values=())
    assert g["recall"].is_monotonic_increasing
    full = g[g["policy"] == "top 100%"].iloc[0]
    assert full["recall"] == pytest.approx(1.0)
    assert full["lift"] == pytest.approx(1.0)
    assert g.iloc[0]["lift"] > 1.5  # informative synthetic score ranks positives first


def test_ties_broken_by_row_id():
    p = pd.DataFrame({"selection_id": "s", "row_id": [5, 1, 3], "actual": [0, 1, 0], "score": [0.5, 0.5, 0.5]})
    assert fmi.ranked(p)["row_id"].tolist() == [1, 3, 5]


def test_value_scenarios_net_and_break_even():
    g = pd.DataFrame([{"model": "M", "policy": "top 200", "calls": 200, "subscriptions": 100,
                       "random_expected": 20.0, "calls_per_subscription": 2.0}])
    s = fmi.value_scenarios(g, ratios=(1, 2, 5))
    assert s["net_units"].tolist() == [-100, 0, 300]
    assert (s["break_even_value"] == 2.0).all()
    assert s["best_for_value"].all()  # single policy is best for every ratio


def test_error_profile_shares_sum_to_one():
    p = _preds(n=300)
    p["year"] = np.where(np.arange(300) < 200, 2008, 2009)
    p["poutcome"] = "nonexistent"
    p["contact"] = np.where(np.arange(300) % 2, "cellular", "telephone")
    p["age"], p["job"], p["campaign"], p["default"] = 40, "admin.", 1, "no"
    e = fmi.error_profile(p, 0.4)
    for seg, grp in e.groupby("segment"):
        assert grp["n"].sum() == 300
        assert grp["share_of_all_false_positives"].sum() == pytest.approx(1.0)
        assert grp["share_of_all_false_negatives"].sum() == pytest.approx(1.0)


def test_calibration_deciles_cover_everything():
    c = fmi.calibration_by_decile(_preds(n=400))
    assert c["n"].sum() == 400 and len(c) == 10
    assert c["cumulative_recall"].iloc[-1] == pytest.approx(1.0)
    assert c["mean_score"].is_monotonic_decreasing


def test_attach_features_detects_wrong_raw_file():
    raw = pd.DataFrame({"month": ["may"] * 4, "y": ["no", "yes", "no", "no"], "pdays": 999})
    preds = pd.DataFrame({"selection_id": "s", "row_id": [0, 1], "actual": [0, 1], "score": [0.1, 0.9]})
    assert len(fmi.attach_features(preds, raw)) == 2
    preds.loc[0, "actual"] = 1
    with pytest.raises(ValueError, match="wrong raw file"):
        fmi.attach_features(preds, raw)


def test_list_overlap():
    a = _preds(n=100)
    assert fmi.list_overlap(a, a, k=10) == {"k": 10, "shared": 10, "jaccard": 1.0}
