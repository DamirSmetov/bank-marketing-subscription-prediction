"""DA-10: compare models with and without the macro-economic features on aligned splits.

"Aligned" = for every comparison the two variants use exactly the same rows for training and for
evaluation, the same preprocessing (`build_preprocessor`) and the same estimator settings
(`src/modeling/models.py`, initial configurations). Only `features.use_macro` changes.

Splits:
  * random     — the team's stratified random split (`src/modeling/split.py`): train / validation / test;
  * time 60→80 — train on the first 60% of contacts (row order = date order), test on the next 20%;
  * time 80→100 — train on the first 80%, test on the last 20% (the "next campaign" view).

Business questions answered:
  1. How much does the macro group add to ranking quality (AP, ROC-AUC, precision and lift in the
     top 10% of the call list) — with a paired bootstrap CI on the random test set?
  2. Does the gain survive out of time?
  3. Does macro help to rank clients *inside the same month* (the real call-list decision: on a
     given day every client has the same macro values)?
  4. Is macro more useful than a plain calendar counter (placebo: the 5 macro columns replaced by
     the month index)? And what is left when daily `euribor3m` is replaced by its monthly median?
  5. How different are the call lists (overlap of the top 10%, share of 2009–2010 contacts)?

Usage (from repo root, needs the raw CSV and the modeling requirements):
    python -m src.analysis.economic_feature_comparison

Outputs:
    reports/tables/economic_feature_comparison.csv               metrics per split x model x variant
    reports/tables/economic_feature_comparison_bootstrap.csv     paired bootstrap deltas (random test)
    reports/tables/economic_feature_comparison_within_period.csv within-month ROC-AUC (random hold-out)
    reports/tables/economic_feature_comparison_lists.csv         top-10% list overlap and composition
    reports/figures/economic_feature_comparison.png
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

MODELS = ["Logistic Regression", "HistGradientBoosting", "XGBoost"]
MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
TOP_SHARE = 0.10
K_FIXED = 200  # Damir's campaign capacity (business_simulation.md)

INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
COLORS = {"without macro": "#9ec5f0", "with macro": "#257de0", "calendar placebo": "#b0b0b0"}


@dataclass(frozen=True)
class Fold:
    """One aligned train / evaluation pair."""

    split: str
    evaluated_on: str
    X_train: pd.DataFrame
    y_train: pd.Series
    X_eval: pd.DataFrame
    y_eval: pd.Series
    period_train: pd.Series
    period_eval: pd.Series


# --------------------------------------------------------------------------- metrics
def top_k_metrics(y: np.ndarray, score: np.ndarray, k: int) -> dict:
    """Precision, recall and lift in the k highest scores (ties broken by row order)."""
    y = np.asarray(y)
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")[:k]
    hits = int(y[order].sum())
    base = y.mean()
    return {"k": k, "hits_at_k": hits, "precision_at_k": hits / k, "recall_at_k": hits / max(y.sum(), 1),
            "lift_at_k": (hits / k) / base if base > 0 else np.nan}


def ranking_metrics(y: np.ndarray, score: np.ndarray, top_share: float = TOP_SHARE) -> dict:
    k = max(1, int(round(top_share * len(y))))
    top = top_k_metrics(y, score, k)
    return {"positive_rate": float(np.mean(y)), "average_precision": float(average_precision_score(y, score)),
            "roc_auc": float(roc_auc_score(y, score)), "top10_k": k,
            "precision_top10": top["precision_at_k"], "recall_top10": top["recall_at_k"],
            "lift_top10": top["lift_at_k"]}


def within_group_auc(y: pd.Series, score: pd.Series, group: pd.Series, min_n: int = 30) -> tuple[float, int]:
    """Size-weighted mean ROC-AUC computed separately inside each group (e.g. derived month).

    Groups with fewer than `min_n` rows or only one class are skipped. Returns (AUC, groups used).
    """
    aucs, weights = [], []
    for _, idx in group.groupby(group).groups.items():
        yy = y.loc[idx]
        if len(yy) < min_n or yy.nunique() < 2:
            continue
        aucs.append(roc_auc_score(yy, score.loc[idx]))
        weights.append(len(yy))
    return (float(np.average(aucs, weights=weights)), len(aucs)) if aucs else (np.nan, 0)


def paired_bootstrap(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, n_boot: int = 2000,
                     seed: int = 42, top_share: float = TOP_SHARE) -> dict:
    """Bootstrap CI of (metric with B) - (metric with A) on the same resampled rows."""
    rng = np.random.default_rng(seed)
    y, s_a, s_b = np.asarray(y), np.asarray(s_a, dtype=float), np.asarray(s_b, dtype=float)
    k = max(1, int(round(top_share * len(y))))
    d_ap, d_prec = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d_ap.append(average_precision_score(y[i], s_b[i]) - average_precision_score(y[i], s_a[i]))
        d_prec.append(top_k_metrics(y[i], s_b[i], k)["precision_at_k"]
                      - top_k_metrics(y[i], s_a[i], k)["precision_at_k"])
    point_ap = average_precision_score(y, s_b) - average_precision_score(y, s_a)
    point_prec = top_k_metrics(y, s_b, k)["precision_at_k"] - top_k_metrics(y, s_a, k)["precision_at_k"]
    return {
        "delta_ap": point_ap, "delta_ap_low": np.percentile(d_ap, 2.5), "delta_ap_high": np.percentile(d_ap, 97.5),
        "delta_precision_top10": point_prec, "delta_precision_top10_low": np.percentile(d_prec, 2.5),
        "delta_precision_top10_high": np.percentile(d_prec, 97.5), "n_boot": len(d_ap),
    }


def list_overlap(score_a: np.ndarray, score_b: np.ndarray, top_share: float = TOP_SHARE) -> float:
    """Jaccard overlap of the two top-`top_share` call lists."""
    k = max(1, int(round(top_share * len(score_a))))
    a = set(np.argsort(-np.asarray(score_a), kind="stable")[:k])
    b = set(np.argsort(-np.asarray(score_b), kind="stable")[:k])
    return len(a & b) / len(a | b)


def calendar_placebo(X: pd.DataFrame, period: pd.Series) -> pd.DataFrame:
    """Replace the 5 macro columns with the month counter (0 = 2008-05). Same columns, no economics."""
    yr = period.str[:4].astype(int)
    mm = period.str[5:].astype(int)
    counter = ((yr - 2008) * 12 + mm - 5).astype(float)
    out = X.copy()
    for c in MACRO:
        out[c] = counter.loc[out.index].to_numpy()
    return out


def monthly_euribor(X: pd.DataFrame, period: pd.Series) -> pd.DataFrame:
    """Replace daily `euribor3m` by its median in the same derived month (other macro columns are monthly already).

    Inside a month `euribor3m` takes ~14 different daily values, so it can tell call *days* apart.
    This variant keeps the economic level but removes that day stamp.
    """
    out = X.copy()
    out["euribor3m"] = out["euribor3m"].groupby(period.loc[out.index]).transform("median")
    return out


# --------------------------------------------------------------------------- splits
def aligned_folds(time_windows: tuple[tuple[float, float, float], ...] = ((0.0, 0.6, 0.8), (0.0, 0.8, 1.0))
                  ) -> list[Fold]:
    """The team's random split plus chronological windows built from the same cleaned rows."""
    from src.modeling.split import load_modeling_split

    s = load_modeling_split()
    folds = [
        Fold("random", "validation", s.train.X, s.train.y, s.validation.X, s.validation.y,
             s.train.period, s.validation.period),
        Fold("random", "test", s.train.X, s.train.y, s.test.X, s.test.y, s.train.period, s.test.period),
    ]
    X = pd.concat([s.train.X, s.validation.X, s.test.X]).sort_index()
    y = pd.concat([s.train.y, s.validation.y, s.test.y]).loc[X.index]
    period = pd.concat([s.train.period, s.validation.period, s.test.period]).loc[X.index]
    n = len(X)
    for start, cut, end in time_windows:
        tr = slice(int(start * n), int(cut * n))
        ev = slice(int(cut * n), int(end * n))
        folds.append(Fold(f"time {cut:.0%}→{end:.0%}", "next period", X.iloc[tr], y.iloc[tr], X.iloc[ev],
                          y.iloc[ev], period.iloc[tr], period.iloc[ev]))
    return folds


# --------------------------------------------------------------------------- experiment
def fit_score(model_name: str, use_macro: bool, X_train, y_train, X_eval) -> np.ndarray:
    from src.modeling.models import build_model_pipeline

    pipe = build_model_pipeline(model_name, use_macro=use_macro)
    pipe.fit(X_train, y_train)
    pos = pipe.classes_.tolist().index(1)
    return pipe.predict_proba(X_eval)[:, pos]


def run_comparison(folds: list[Fold], models: list[str] = MODELS, n_boot: int = 2000) -> dict[str, pd.DataFrame]:
    metrics, boots, lists = [], [], []
    scores: dict[tuple[str, str, str, str], pd.Series] = {}
    for f in folds:
        variants = {"without macro": (False, f.X_train, f.X_eval), "with macro": (True, f.X_train, f.X_eval)}
        if f.split == "random":
            variants["calendar placebo"] = (True, calendar_placebo(f.X_train, f.period_train),
                                            calendar_placebo(f.X_eval, f.period_eval))
            variants["with macro, monthly euribor"] = (True, monthly_euribor(f.X_train, f.period_train),
                                                       monthly_euribor(f.X_eval, f.period_eval))
        for m in models:
            for v, (use_macro, Xtr, Xev) in variants.items():
                s = fit_score(m, use_macro, Xtr, f.y_train, Xev)
                scores[(f.split, f.evaluated_on, m, v)] = pd.Series(s, index=f.X_eval.index)
                row = {"split": f.split, "evaluated_on": f.evaluated_on, "model": m, "variant": v,
                       "train_rows": len(f.y_train), "eval_rows": len(f.y_eval),
                       **ranking_metrics(f.y_eval.to_numpy(), s)}
                if f.split == "random" and f.evaluated_on == "test":
                    top = top_k_metrics(f.y_eval.to_numpy(), s, K_FIXED)
                    row.update({"hits_at_200": top["hits_at_k"], "precision_at_200": top["precision_at_k"],
                                "lift_at_200": top["lift_at_k"]})
                metrics.append(row)
            a = scores[(f.split, f.evaluated_on, m, "without macro")]
            b = scores[(f.split, f.evaluated_on, m, "with macro")]
            if f.evaluated_on == "test":
                boots.append({"split": f.split, "model": m,
                              **paired_bootstrap(f.y_eval.to_numpy(), a.to_numpy(), b.to_numpy(), n_boot)})
            k = max(1, int(round(TOP_SHARE * len(a))))
            late = f.period_eval.str[:4].isin(["2009", "2010"])
            for v in variants:
                sc = scores[(f.split, f.evaluated_on, m, v)]
                top_idx = sc.sort_values(ascending=False, kind="stable").index[:k]
                lists.append({"split": f.split, "evaluated_on": f.evaluated_on, "model": m, "variant": v,
                              "share_2009_2010_in_top10_pct": 100 * late.loc[top_idx].mean(),
                              "share_2009_2010_in_eval_pct": 100 * late.mean(),
                              "jaccard_top10_vs_without_macro": list_overlap(a.to_numpy(), sc.to_numpy())})

    # Within-month ranking on the pooled random hold-out (validation + test: more rows per month).
    within = []
    rand = [f for f in folds if f.split == "random"]
    if rand:
        y_hold = pd.concat([f.y_eval for f in rand])
        per_hold = pd.concat([f.period_eval for f in rand])
        year_hold = per_hold.str[:4]
        for m in models:
            for v in ("without macro", "with macro", "with macro, monthly euribor", "calendar placebo"):
                sc = pd.concat([scores[("random", f.evaluated_on, m, v)] for f in rand])
                auc_m, n_m = within_group_auc(y_hold, sc, per_hold)
                auc_y, _ = within_group_auc(y_hold, sc, year_hold)
                within.append({"model": m, "variant": v, "holdout_rows": len(y_hold),
                               "pooled_roc_auc": roc_auc_score(y_hold, sc),
                               "within_year_roc_auc": auc_y, "within_month_roc_auc": auc_m,
                               "months_used": n_m})
    return {"metrics": pd.DataFrame(metrics), "bootstrap": pd.DataFrame(boots),
            "within": pd.DataFrame(within), "lists": pd.DataFrame(lists)}


# --------------------------------------------------------------------------- plot
def plot_comparison(metrics: pd.DataFrame, out_path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    d = metrics[(metrics["evaluated_on"] != "validation")]
    splits = list(dict.fromkeys(d["split"]))
    fig, axes = plt.subplots(1, len(splits), figsize=(4.3 * len(splits), 4.6), dpi=130, sharey=False)
    axes = np.atleast_1d(axes)
    for ax, sp in zip(axes, splits):
        part = d[d["split"] == sp]
        variants = [v for v in COLORS if v in set(part["variant"])]
        x = np.arange(len(MODELS))
        w = 0.8 / len(variants)
        for j, v in enumerate(variants):
            vals = part[part["variant"] == v].set_index("model").reindex(MODELS)["average_precision"]
            bars = ax.bar(x + (j - (len(variants) - 1) / 2) * w, vals, width=w, color=COLORS[v], label=v)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005, f"{val:.2f}", ha="center",
                        fontsize=6.5, color=INK_2)
        base = part["positive_rate"].iloc[0]
        ax.axhline(base, color=INK_2, linewidth=0.8, linestyle="--")
        ax.text(-0.45, base + 0.005, f"base rate {base:.2f}", fontsize=7, color=INK_2, va="bottom", ha="left")
        ax.set_xticks(x, ["LogReg", "HistGB", "XGBoost"], fontsize=8)
        ax.set_title(f"{sp} ({part['evaluated_on'].iloc[0]})", loc="left", fontsize=10, color=INK)
        ax.set_ylim(0, max(0.75, part["average_precision"].max() + 0.08))
        ax.set_xlim(-0.5, len(MODELS) - 0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0, colors=INK_2, labelsize=7)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Average Precision (PR-AUC)", color=INK_2, fontsize=8)
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.suptitle("Macro features help on a random split, but a calendar counter does the same — "
                 "and out of time the gain is gone", x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.1, top=0.84, wspace=0.18)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fig", default="reports/figures/economic_feature_comparison.png")
    p.add_argument("--tables-dir", default="reports/tables")
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args(argv)

    out = run_comparison(aligned_folds(), n_boot=args.n_boot)
    t = Path(args.tables_dir)
    t.mkdir(parents=True, exist_ok=True)
    out["metrics"].round(4).to_csv(t / "economic_feature_comparison.csv", index=False)
    out["bootstrap"].round(4).to_csv(t / "economic_feature_comparison_bootstrap.csv", index=False)
    out["within"].round(4).to_csv(t / "economic_feature_comparison_within_period.csv", index=False)
    out["lists"].round(4).to_csv(t / "economic_feature_comparison_lists.csv", index=False)
    plot_comparison(out["metrics"], args.fig)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for name, frame in out.items():
            print(f"\n{name}:\n", frame.round(4))
    return out


if __name__ == "__main__":
    main()
