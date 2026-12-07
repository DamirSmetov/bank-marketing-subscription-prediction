"""DA-11: translate the frozen final-model results into business language.

The script does NOT retrain or re-select anything. It reads the frozen test outputs written by
`python -m src.modeling.final_evaluation test` and:

  1. checks that the metrics recomputed from the saved test predictions equal the frozen
     metrics table (AP, ROC-AUC, confusion matrix at the frozen threshold, top-200 hits);
  2. expresses the confusion matrix per 1,000 contacts (calls made, subscriptions found,
     wasted calls, missed subscribers);
  3. builds a gains table: what happens if the bank calls the top 5 / 10 / 20 / 30 / 50 / 100 %
     of the scored list (precision, share of all subscribers found, lift, calls per subscription);
  4. turns the gains table into value scenarios (subscription value expressed in call costs,
     the same convention as `business_simulation.md`) and finds the break-even value per policy;
  5. profiles the errors (false positives = wasted calls, false negatives = missed subscribers)
     by derived year and by the segments used in DA-07/DA-09;
  6. checks calibration (mean score vs observed rate) by score decile and by year;
  7. compares the frozen model's list with the macro-free reference model (DA-10, M1).

Usage (from repo root):
    python -m src.analysis.final_model_interpretation --data data/raw/bank-additional-full.csv

Outputs:
    reports/tables/final_model_gains.csv          gains / lift table for both models
    reports/tables/final_model_value_scenarios.csv net value per policy and value ratio
    reports/tables/final_model_error_profile.csv  errors and calibration by segment
    reports/tables/final_model_calibration.csv    mean score vs observed rate by score decile
    reports/figures/final_model_interpretation.png gains curve + precision/recall vs list share + errors by year

All statements are associations on one stratified random test sample of historical contacts.
Nothing here says that calling a client causes a subscription.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.analysis.economic_analysis import add_helpers
from src.analysis.target_distribution import load_data

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"

# Frozen outputs of the active configuration (final_model.use_macro: true) and of the
# macro-free reference run (kept at the original paths, see README "Modeling").
FROZEN_METRICS = TABLES / "with_macro" / "final_test_metrics.csv"
FROZEN_PREDICTIONS = TABLES / "with_macro" / "final_test_predictions.csv"
REFERENCE_METRICS = TABLES / "final_test_metrics.csv"
REFERENCE_PREDICTIONS = TABLES / "final_test_predictions.csv"

LIST_SHARES = (0.05, 0.10, 0.20, 0.30, 0.50, 1.00)
VALUE_RATIOS = (1, 2, 5, 10, 20)
PER_CONTACTS = 1_000
CALL_CAPACITY = 200  # same fixed capacity as src/modeling/final_evaluation.py

# Segments re-used from DA-07 / DA-09 (label -> rule on the raw columns).
SEGMENTS = {
    "poutcome": lambda d: d["poutcome"],
    "contact": lambda d: d["contact"],
    "age band": lambda d: pd.cut(d["age"], [0, 24, 59, 200], labels=["< 25", "25-59", "60+"]).astype(str),
    "job group": lambda d: np.where(d["job"].isin(["retired", "student"]), "retired / student",
                                    np.where(d["job"] == "blue-collar", "blue-collar", "other")),
    "campaign contacts": lambda d: np.where(d["campaign"] >= 6, "6+", "1-5"),
    "default": lambda d: np.where(d["default"] == "unknown", "unknown", "known"),
}

INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
COLOR_FROZEN = "#257de0"
COLOR_REF = "#e07b25"
COLOR_RANDOM = "#9a9a9a"
COLOR_FP = "#d14b4b"
COLOR_FN = "#8a63d2"
COLOR_TP = "#3a9b5c"


# --------------------------------------------------------------------------- loading / checks
def load_frozen(metrics_path: Path, predictions_path: Path) -> tuple[pd.Series, pd.DataFrame]:
    """Frozen metrics row and test predictions of one selection (must share the selection ID)."""
    metrics = pd.read_csv(metrics_path)
    if len(metrics) != 1:
        raise ValueError(f"Expected one frozen metrics row in {metrics_path}, found {len(metrics)}.")
    row = metrics.iloc[0]
    preds = pd.read_csv(predictions_path)
    ids = set(preds["selection_id"].unique())
    if ids != {row["selection_id"]}:
        raise ValueError(f"Predictions {sorted(ids)} do not match frozen selection {row['selection_id']}.")
    if not set(preds["actual"].unique()) <= {0, 1}:
        raise ValueError("`actual` must be 0/1.")
    return row, preds


def ranked(preds: pd.DataFrame) -> pd.DataFrame:
    """Descending score; ties broken by source row ID (same rule as the modeling code)."""
    return preds.sort_values(["score", "row_id"], ascending=[False, True]).reset_index(drop=True)


def recompute_metrics(preds: pd.DataFrame, threshold: float, k: int = CALL_CAPACITY) -> dict:
    y, s = preds["actual"].to_numpy(), preds["score"].to_numpy()
    flag = s >= threshold
    top = ranked(preds).head(k)
    return {
        "average_precision": average_precision_score(y, s),
        "roc_auc": roc_auc_score(y, s),
        "true_positives": int((flag & (y == 1)).sum()),
        "false_positives": int((flag & (y == 0)).sum()),
        "false_negatives": int((~flag & (y == 1)).sum()),
        "true_negatives": int((~flag & (y == 0)).sum()),
        "top_k_observed_positives": int(top["actual"].sum()),
    }


def check_consistency(preds: pd.DataFrame, frozen: pd.Series, tol: float = 1e-9) -> dict:
    """Raise if anything recomputed from the saved predictions differs from the frozen table."""
    got = recompute_metrics(preds, float(frozen["validation_threshold"]), int(frozen.get("k", CALL_CAPACITY)))
    if len(preds) != int(frozen["test_size"]):
        raise ValueError(f"Prediction rows {len(preds)} != frozen test size {frozen['test_size']}.")
    for key, value in got.items():
        ref = frozen[key]
        if isinstance(value, int):
            if value != int(ref):
                raise ValueError(f"{key}: recomputed {value} != frozen {ref}")
        elif abs(value - float(ref)) > tol:
            raise ValueError(f"{key}: recomputed {value:.10f} != frozen {float(ref):.10f}")
    return got


# --------------------------------------------------------------------------- business views
def confusion_per_contacts(preds: pd.DataFrame, threshold: float, per: int = PER_CONTACTS) -> dict:
    """Threshold decision expressed per `per` scored contacts."""
    n = len(preds)
    m = recompute_metrics(preds, threshold)
    calls = m["true_positives"] + m["false_positives"]
    positives = m["true_positives"] + m["false_negatives"]
    scale = per / n
    return {
        "contacts": per,
        "calls_made": calls * scale,
        "subscriptions_found": m["true_positives"] * scale,
        "wasted_calls": m["false_positives"] * scale,
        "missed_subscribers": m["false_negatives"] * scale,
        "correctly_skipped": m["true_negatives"] * scale,
        "subscribers_in_pool": positives * scale,
        "share_of_list_called": calls / n,
        "precision": m["true_positives"] / calls if calls else np.nan,
        "recall": m["true_positives"] / positives if positives else np.nan,
        "calls_per_subscription": calls / m["true_positives"] if m["true_positives"] else np.nan,
        "random_calls_per_subscription": n / positives,
    }


def gains_table(preds: pd.DataFrame, shares=LIST_SHARES, model: str = "", k_values=(CALL_CAPACITY,)) -> pd.DataFrame:
    """Call the top share of the ranked list: what is found, at what cost."""
    r = ranked(preds)
    n, total = len(r), int(r["actual"].sum())
    base = total / n
    cut_offs = [(f"top {s:.0%}", int(round(s * n))) for s in shares] + [(f"top {k}", k) for k in k_values]
    rows = []
    for label, calls in cut_offs:
        calls = max(1, min(calls, n))
        found = int(r["actual"].head(calls).sum())
        rows.append({
            "model": model, "policy": label, "calls": calls, "share_of_list": calls / n,
            "subscriptions": found, "precision": found / calls, "recall": found / total,
            "lift": (found / calls) / base, "random_expected": calls * base,
            "calls_per_subscription": calls / found if found else np.nan,
            "min_score_called": float(r["score"].iloc[calls - 1]),
        })
    return pd.DataFrame(rows)


def value_scenarios(gains: pd.DataFrame, ratios=VALUE_RATIOS) -> pd.DataFrame:
    """Net value in call-cost units = subscriptions * value - calls (one call = 1 unit).

    Same convention as business_simulation.md: no bank costs or revenue were supplied, so the
    subscription value is a scenario, not an estimate. Break-even value = calls / subscriptions.
    """
    rows = []
    for _, g in gains.iterrows():
        for v in ratios:
            rows.append({
                "model": g["model"], "policy": g["policy"], "calls": g["calls"],
                "subscriptions": g["subscriptions"], "value_in_call_costs": v,
                "net_units": g["subscriptions"] * v - g["calls"],
                "random_net_units": g["random_expected"] * v - g["calls"],
                "break_even_value": g["calls_per_subscription"],
            })
    out = pd.DataFrame(rows)
    out["best_for_value"] = False
    for (model, v), grp in out.groupby(["model", "value_in_call_costs"]):
        out.loc[grp["net_units"].idxmax(), "best_for_value"] = True
    return out


def error_profile(df: pd.DataFrame, threshold: float, segments=SEGMENTS) -> pd.DataFrame:
    """Errors and calibration-in-the-large per segment. `df` = predictions joined with raw columns."""
    d = df.copy()
    d["flag"] = d["score"] >= threshold
    groups = {"derived year": d["year"].astype(str)}
    groups.update({name: pd.Series(rule(d), index=d.index).astype(str) for name, rule in segments.items()})
    total_fp = int((d["flag"] & (d["actual"] == 0)).sum())
    total_fn = int((~d["flag"] & (d["actual"] == 1)).sum())
    rows = []
    for name, labels in groups.items():
        for level, g in d.groupby(labels):
            tp = int((g["flag"] & (g["actual"] == 1)).sum())
            fp = int((g["flag"] & (g["actual"] == 0)).sum())
            fn = int((~g["flag"] & (g["actual"] == 1)).sum())
            pos, flagged = int(g["actual"].sum()), int(g["flag"].sum())
            rows.append({
                "segment": name, "level": level, "n": len(g), "share_of_test": len(g) / len(d),
                "positives": pos, "positive_rate": pos / len(g), "flagged": flagged,
                "flagged_share": flagged / len(g), "true_positives": tp, "false_positives": fp,
                "false_negatives": fn,
                "precision": tp / flagged if flagged else np.nan,
                "recall": tp / pos if pos else np.nan,
                "share_of_all_false_positives": fp / total_fp if total_fp else np.nan,
                "share_of_all_false_negatives": fn / total_fn if total_fn else np.nan,
                "mean_score": g["score"].mean(),
                "score_minus_rate_pp": 100 * (g["score"].mean() - pos / len(g)),
                "small": len(g) < 100,
            })
    return pd.DataFrame(rows)


def calibration_by_decile(preds: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    r = ranked(preds)
    r["decile"] = np.minimum(np.arange(len(r)) * bins // len(r) + 1, bins)  # 1 = highest scores
    out = r.groupby("decile").agg(n=("actual", "size"), positives=("actual", "sum"),
                                  mean_score=("score", "mean"), observed_rate=("actual", "mean"),
                                  min_score=("score", "min"), max_score=("score", "max")).reset_index()
    out["cumulative_recall"] = out["positives"].cumsum() / out["positives"].sum()
    return out


def list_overlap(a: pd.DataFrame, b: pd.DataFrame, k: int = CALL_CAPACITY) -> dict:
    top_a = set(ranked(a).head(k)["row_id"])
    top_b = set(ranked(b).head(k)["row_id"])
    return {"k": k, "shared": len(top_a & top_b), "jaccard": len(top_a & top_b) / len(top_a | top_b)}


def attach_features(preds: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Join predictions to raw columns by source row ID (index of the raw file, duplicates dropped later)."""
    helpers = add_helpers(raw)
    missing = set(preds["row_id"]) - set(helpers.index)
    if missing:
        raise ValueError(f"{len(missing)} prediction row IDs are not in the raw file.")
    joined = preds.join(helpers, on="row_id")
    if not (joined["y_bin"].to_numpy() == joined["actual"].to_numpy()).all():
        raise ValueError("Raw target does not match `actual` in the predictions: wrong raw file?")
    if "period_pred" in joined and not (joined["period"] == joined["period_pred"]).all():
        raise ValueError("Derived period differs from the prediction file.")
    return joined


# --------------------------------------------------------------------------- figure
def plot(gains_frozen, gains_ref, preds, threshold, errors, out_path: Path, frozen_label, ref_label) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    # 1. gains curve
    ax = axes[0]
    for p, color, label in ((preds["frozen"], COLOR_FROZEN, frozen_label), (preds["ref"], COLOR_REF, ref_label)):
        r = ranked(p)
        x = np.arange(1, len(r) + 1) / len(r)
        ax.plot(x, r["actual"].cumsum() / r["actual"].sum(), color=color, lw=2, label=label)
    ax.plot([0, 1], [0, 1], color=COLOR_RANDOM, ls="--", lw=1.2, label="random calling")
    ax.set_title("Share of all subscribers found", color=INK, loc="left")
    ax.set_xlabel("share of the scored list called")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    # 2. precision / recall vs share called (frozen model) + threshold
    ax = axes[1]
    r = ranked(preds["frozen"])
    x = np.arange(1, len(r) + 1) / len(r)
    cum = r["actual"].cumsum()
    ax.plot(x, cum / np.arange(1, len(r) + 1), color=COLOR_FROZEN, lw=2, label="precision (hit rate of calls)")
    ax.plot(x, cum / cum.iloc[-1], color=COLOR_TP, lw=2, label="recall (share of subscribers found)")
    ax.axhline(r["actual"].mean(), color=COLOR_RANDOM, ls="--", lw=1.2, label="random hit rate")
    share_thr = (r["score"] >= threshold).mean()
    ax.axvline(share_thr, color=INK_2, ls=":", lw=1.2)
    ax.text(share_thr + 0.01, 0.93, f"frozen threshold\n({share_thr:.0%} of list)", color=INK_2, fontsize=8, va="top")
    ax.set_xscale("log")
    ax.set_xlim(0.01, 1)
    ax.set_title("Trade-off: hit rate vs coverage", color=INK, loc="left")
    ax.set_xlabel("share of the scored list called (log scale)")
    ax.legend(frameon=False, fontsize=8, loc="center left")
    # 3. errors by derived year
    ax = axes[2]
    e = errors[errors["segment"] == "derived year"].sort_values("level")
    idx = np.arange(len(e))
    w = 0.27
    ax.bar(idx - w, e["true_positives"], w, color=COLOR_TP, label="subscribers found (TP)")
    ax.bar(idx, e["false_positives"], w, color=COLOR_FP, label="wasted calls (FP)")
    ax.bar(idx + w, e["false_negatives"], w, color=COLOR_FN, label="missed subscribers (FN)")
    ax.set_xticks(idx, [f"{lv}\n(n={n:,}, rate {pr:.0%})" for lv, n, pr in zip(e["level"], e["n"], e["positive_rate"])])
    ax.set_title("Errors at the frozen threshold, by derived year", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    for a in axes:
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=INK_2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- main
def run(data_path: Path, out_tables: Path = TABLES, out_figures: Path = FIGURES,
        frozen_paths=(FROZEN_METRICS, FROZEN_PREDICTIONS),
        reference_paths=(REFERENCE_METRICS, REFERENCE_PREDICTIONS)) -> dict:
    frozen, preds = load_frozen(*frozen_paths)
    ref, ref_preds = load_frozen(*reference_paths)
    if set(preds["row_id"]) != set(ref_preds["row_id"]):
        raise ValueError("Frozen and reference models were not scored on the same test rows.")
    check_consistency(preds, frozen)
    check_consistency(ref_preds, ref)

    thr = float(frozen["validation_threshold"])
    frozen_label = f"{frozen['model']} with macro (frozen)" if bool(frozen["use_macro"]) else f"{frozen['model']} (frozen)"
    ref_label = f"{ref['model']} without macro (reference)"

    gains = pd.concat([gains_table(preds, model=frozen_label), gains_table(ref_preds, model=ref_label)],
                      ignore_index=True)
    scenarios = value_scenarios(gains)
    raw = load_data(data_path)
    joined = attach_features(preds.rename(columns={"period": "period_pred"}), raw)
    errors = error_profile(joined, thr)
    errors.insert(0, "selection_id", frozen["selection_id"])
    calib = calibration_by_decile(preds)
    calib.insert(0, "selection_id", frozen["selection_id"])

    out_tables.mkdir(parents=True, exist_ok=True)
    gains.to_csv(out_tables / "final_model_gains.csv", index=False)
    scenarios.to_csv(out_tables / "final_model_value_scenarios.csv", index=False)
    errors.to_csv(out_tables / "final_model_error_profile.csv", index=False)
    calib.to_csv(out_tables / "final_model_calibration.csv", index=False)
    fig = plot(gains[gains["model"] == frozen_label], gains[gains["model"] == ref_label],
               {"frozen": preds, "ref": ref_preds}, thr, errors,
               out_figures / "final_model_interpretation.png", frozen_label, ref_label)
    return {
        "frozen": frozen, "reference": ref,
        "per_1000": confusion_per_contacts(preds, thr),
        "per_1000_reference": confusion_per_contacts(ref_preds, float(ref["validation_threshold"])),
        "gains": gains, "scenarios": scenarios, "errors": errors, "calibration": calib,
        "overlap": list_overlap(preds, ref_preds), "figure": fig,
    }


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(ROOT / "data" / "raw" / "bank-additional-full.csv"))
    args = ap.parse_args(argv)
    res = run(Path(args.data))
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("Consistency with frozen evaluation: OK")
    print("Per 1,000 contacts (frozen):", {k: round(v, 3) for k, v in res["per_1000"].items()})
    print("Per 1,000 contacts (reference):", {k: round(v, 3) for k, v in res["per_1000_reference"].items()})
    print(res["gains"].round(4).to_string(index=False))
    print("Top-200 overlap:", res["overlap"])
    print(f"Figure: {res['figure']}")
    return res


if __name__ == "__main__":
    main()
