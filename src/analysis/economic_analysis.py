"""DA-06: macro-economic indicators — correlations, time confounding, feature-group test.

Questions answered:
  1. How do the 5 macro indicators relate to each other (Pearson/Spearman, VIF)?
  2. How do they relate to the target `y`?
  3. Are they just a proxy for *when* the call happened (temporal confounding)?
  4. Should they be tested as a separate feature group in modelling?

Usage (from repo root):
    python -m src.analysis.economic_analysis --data data/raw/bank-additional-full.csv

Outputs:
    reports/figures/economic_correlations.png      correlation heatmap + correlation with y (overall vs within-year)
    reports/figures/economic_over_time.png         indicators and yes-rate per month (derived year)
    reports/tables/economic_correlations.csv       Pearson matrix (macro + y + time index)
    reports/tables/economic_periods.csv            one row per derived year-month
    reports/tables/economic_feature_groups.csv     model comparison with / without the macro group
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.target_distribution import load_data
from src.analysis.time_utils import derive_period, derive_year

TARGET = "y"
MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
# Pre-call client/campaign features (duration excluded: leakage; macro handled separately).
BASE_NUMERIC = ["age", "campaign", "previous"]
BASE_CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
                    "contact", "month", "day_of_week", "poutcome"]

COLOR_MAIN = "#257de0"
COLOR_2 = "#d0453a"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"


def add_helpers(df: pd.DataFrame) -> pd.DataFrame:
    """Binary target, derived year/period, normalised row-order time index (0..1)."""
    out = df.copy()
    y = out[TARGET].astype(str).str.strip().str.lower()
    bad = set(y.unique()) - {"yes", "no"}
    if bad:
        raise ValueError(f"Unexpected target labels: {sorted(bad)}")
    out["y_bin"] = (y == "yes").astype(int)
    out["year"] = derive_year(out)
    out["period"] = derive_period(out)
    out["time_index"] = np.arange(len(out)) / max(len(out) - 1, 1)
    # pdays != 999 means "a day count was recorded" — NOT "contacted before" (that is previous > 0;
    # 4,110 previously contacted clients have pdays = 999). See docs/data_dictionary.md, derived flags.
    out["pdays_recorded"] = (out["pdays"] != 999).astype(int) if "pdays" in out else 0
    return out


# --------------------------------------------------------------------------- statistics
def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    cols = MACRO + ["time_index", "y_bin"]
    return df[cols].corr(method=method).round(3)


def vif(df: pd.DataFrame, cols: list[str] = MACRO) -> pd.Series:
    """Variance inflation factor: 1 / (1 - R²) of each column regressed on the others."""
    X = df[cols].astype(float)
    constant = [c for c in cols if X[c].std(ddof=0) == 0]
    out = {c: float("nan") for c in constant}  # VIF undefined for a constant column
    cols = [c for c in cols if c not in constant]
    X = X[cols]
    X = (X - X.mean()) / X.std(ddof=0)
    for c in cols:
        others = X.drop(columns=c).to_numpy()
        A = np.column_stack([np.ones(len(X)), others])
        coef, *_ = np.linalg.lstsq(A, X[c].to_numpy(), rcond=None)
        resid = X[c].to_numpy() - A @ coef
        r2 = 1 - resid.var() / X[c].to_numpy().var()
        out[c] = round(float(1 / max(1 - r2, 1e-12)), 1)
    return pd.Series(out, name="vif").reindex(constant + cols).reindex(
        [c for c in MACRO if c in out] + [c for c in out if c not in MACRO])


def explained_by_period(df: pd.DataFrame, cols: list[str] = MACRO) -> pd.Series:
    """Eta²: share of each indicator's variance explained by the derived year-month.

    1.0 means the indicator is completely determined by the calendar month of the call.
    """
    out = {}
    for c in cols:
        s = df[c].astype(float)
        total = ((s - s.mean()) ** 2).sum()
        group_means = s.groupby(df["period"]).transform("mean")
        between = ((group_means - s.mean()) ** 2).sum()
        out[c] = round(float(between / total), 4) if total > 0 else np.nan
    return pd.Series(out, name="eta2_by_period")


def within_year_correlation(df: pd.DataFrame, cols: list[str] = MACRO, min_rows: int = 500) -> pd.DataFrame:
    """Pearson r between each indicator and y: overall, inside each year, and the size-weighted within-year mean."""
    rows = []
    years = [yr for yr, g in df.groupby("year") if len(g) >= min_rows]
    for c in cols:
        row = {"feature": c, "overall": df[c].corr(df["y_bin"])}
        ws, rs = [], []
        for yr in years:
            g = df[df["year"] == yr]
            r = g[c].corr(g["y_bin"]) if g[c].nunique() > 1 else np.nan
            row[f"r_{yr}"] = r
            if not np.isnan(r):
                ws.append(len(g))
                rs.append(r)
        row["within_year_weighted"] = float(np.average(rs, weights=ws)) if rs else np.nan
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def period_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per derived year-month: volume, yes-rate and the (median) indicator values."""
    g = df.groupby("period", sort=True)
    out = g.agg(n=("y_bin", "size"), n_yes=("y_bin", "sum"), **{c: (c, "median") for c in MACRO})
    out["yes_rate_pct"] = (100 * out["n_yes"] / out["n"]).round(2)
    out["n_distinct_macro_tuples"] = g[[c for c in MACRO if c != "euribor3m"]].apply(
        lambda x: len(x.drop_duplicates()))
    return out.reset_index()


# --------------------------------------------------------------------------- feature-group check
def _model_frame(df: pd.DataFrame, use_base: bool, use_macro: bool):
    num = (BASE_NUMERIC + ["pdays_recorded"] if use_base else []) + (MACRO if use_macro else [])
    cat = BASE_CATEGORICAL if use_base else []
    return [c for c in num if c in df], [c for c in cat if c in df]


def feature_group_comparison(df: pd.DataFrame, random_state: int = 42, n_splits: int = 5,
                             holdout_share: float = 0.2) -> pd.DataFrame:
    """Logistic regression with three feature sets, two validation schemes.

    * random:  stratified K-fold on all rows (mixes years).
    * time:    train on the first (1 - holdout_share) of rows, test on the last rows.
    This is an exploratory check for DA, not the final model.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    sets = {"base (no macro)": (True, False), "macro only": (False, True), "base + macro": (True, True)}
    y = df["y_bin"].to_numpy()
    cut = int(len(df) * (1 - holdout_share))
    rows = []
    for name, (b, m) in sets.items():
        num, cat = _model_frame(df, b, m)
        pre = ColumnTransformer([("num", StandardScaler(), num)] +
                                ([("cat", OneHotEncoder(handle_unknown="ignore"), cat)] if cat else []))
        model = make_pipeline(pre, LogisticRegression(max_iter=2000, class_weight="balanced"))
        X = df[num + cat]

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        pr, roc = [], []
        for tr, te in skf.split(X, y):
            model.fit(X.iloc[tr], y[tr])
            p = model.predict_proba(X.iloc[te])[:, 1]
            pr.append(average_precision_score(y[te], p))
            roc.append(roc_auc_score(y[te], p))
        rows.append({"feature_set": name, "validation": f"random stratified {n_splits}-fold",
                     "pr_auc": np.mean(pr), "pr_auc_sd": np.std(pr), "roc_auc": np.mean(roc),
                     "test_pos_rate": y.mean()})

        model.fit(X.iloc[:cut], y[:cut])
        p = model.predict_proba(X.iloc[cut:])[:, 1]
        rows.append({"feature_set": name, "validation": f"time hold-out (last {holdout_share:.0%} rows)",
                     "pr_auc": average_precision_score(y[cut:], p), "pr_auc_sd": np.nan,
                     "roc_auc": roc_auc_score(y[cut:], p), "test_pos_rate": y[cut:].mean()})
    return pd.DataFrame(rows).round(4)


# --------------------------------------------------------------------------- plots
def plot_correlations(corr: pd.DataFrame, within: pd.DataFrame, out_path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(corr.columns)
    pretty = [lab.replace("y_bin", "y (yes=1)").replace("time_index", "time (row order)") for lab in labels]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6), dpi=130, gridspec_kw={"width_ratios": [1.15, 1]})

    data = corr.to_numpy()
    mask = np.triu(np.ones_like(data, dtype=bool), k=1)
    shown = np.ma.array(data, mask=mask)
    im = ax1.imshow(shown, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(labels)):
        for j in range(i + 1):
            v = data[i, j]
            ax1.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                     color="white" if abs(v) > 0.6 else INK)
    ax1.set_xticks(range(len(labels)), pretty, rotation=40, ha="right", fontsize=8)
    ax1.set_yticks(range(len(labels)), pretty, fontsize=8)
    for s in ax1.spines.values():
        s.set_visible(False)
    ax1.tick_params(length=0, colors=INK)
    ax1.set_title("Pearson correlation (all rows)", loc="left", fontsize=10, color=INK)
    cb = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=7, colors=INK_2)
    cb.outline.set_visible(False)

    w = within.set_index("feature")
    ypos = np.arange(len(w))
    ax2.barh(ypos + 0.18, w["overall"], height=0.34, color=COLOR_MAIN, label="all rows")
    ax2.barh(ypos - 0.18, w["within_year_weighted"], height=0.34, color="#9ec5f0",
             label="within year (weighted mean)")
    for i, (a, b) in enumerate(zip(w["overall"], w["within_year_weighted"])):
        ax2.text(a + (0.01 if a >= 0 else -0.01), i + 0.18, f"{a:.2f}", va="center",
                 ha="left" if a >= 0 else "right", fontsize=8, color=INK)
        ax2.text(b + (0.01 if b >= 0 else -0.01), i - 0.18, f"{b:.2f}", va="center",
                 ha="left" if b >= 0 else "right", fontsize=8, color=INK_2)
    ax2.axvline(0, color=INK_2, linewidth=0.8)
    ax2.set_yticks(ypos, w.index, fontsize=9)
    ax2.set_xlim(-0.45, 0.25)
    ax2.set_xlabel("Pearson r with y", color=INK_2, fontsize=8)
    ax2.set_title("Correlation with y: overall vs inside each year", loc="left", fontsize=10, color=INK)
    ax2.legend(fontsize=8, frameon=False, loc="lower right")
    for s in ("top", "right", "left"):
        ax2.spines[s].set_visible(False)
    ax2.tick_params(length=0, colors=INK_2, labelsize=8)
    ax2.tick_params(axis="y", labelcolor=INK)
    ax2.grid(axis="x", color=GRID, linewidth=0.7)
    ax2.set_axisbelow(True)

    fig.suptitle("Macro-economic indicators: correlated with each other, with time, and with y",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.925, "Associations only. Within-year bars remove most of the 2008 → 2010 time trend "
             "(year derived from row order).", fontsize=8.5, color=INK_2, ha="left")
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.2, top=0.85, wspace=0.45)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def plot_over_time(periods: pd.DataFrame, out_path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p = periods.reset_index(drop=True)
    x = np.arange(len(p))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.4), dpi=130, sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1.1]})
    ax1.plot(x, p["euribor3m"], marker="o", ms=3, color=COLOR_MAIN, label="euribor3m (%)")
    ax1.set_ylabel("euribor3m, %", color=COLOR_MAIN, fontsize=8)
    ax1b = ax1.twinx()
    ax1b.plot(x, p["nr.employed"], marker="s", ms=3, color=COLOR_2, label="nr.employed")
    ax1b.set_ylabel("nr.employed (thousands)", color=COLOR_2, fontsize=8)
    ax1.set_title("Two indicators per derived month (medians)", loc="left", fontsize=10, color=INK)

    bars = ax2.bar(x, p["yes_rate_pct"], color=COLOR_MAIN, width=0.7)
    for b, n in zip(bars, p["n"]):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{n:,}", ha="center",
                 fontsize=6.5, color=INK_2, rotation=90)
    ax2.set_ylim(0, max(100, p["yes_rate_pct"].max() + 15))
    ax2.set_ylabel("% y = yes", color=INK_2, fontsize=8)
    ax2.set_title("Subscription rate per month (number above bar = calls that month)", loc="left",
                  fontsize=10, color=INK)
    ax2.set_xticks(x, p["period"], rotation=60, ha="right", fontsize=7)
    for ax in (ax1, ax1b, ax2):
        ax.tick_params(length=0, colors=INK_2, labelsize=7)
        for s in ("top",):
            ax.spines[s].set_visible(False)
    ax1.grid(axis="y", color=GRID, linewidth=0.7)
    ax2.grid(axis="y", color=GRID, linewidth=0.7)
    ax2.set_axisbelow(True)
    fig.suptitle("When rates fell, call volume fell and the yes-rate rose — all at the same time",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.subplots_adjust(left=0.07, right=0.93, bottom=0.14, top=0.9, hspace=0.3)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", default="data/raw/bank-additional-full.csv")
    p.add_argument("--fig", default="reports/figures/economic_correlations.png")
    p.add_argument("--fig-time", default="reports/figures/economic_over_time.png")
    p.add_argument("--tables-dir", default="reports/tables")
    p.add_argument("--skip-models", action="store_true", help="skip the feature-group model check")
    args = p.parse_args(argv)

    df = add_helpers(load_data(args.data))
    pearson = correlation_matrix(df, "pearson")
    spearman = correlation_matrix(df, "spearman")
    v = vif(df)
    eta = explained_by_period(df)
    within = within_year_correlation(df)
    periods = period_table(df)
    plot_correlations(pearson, within, args.fig)
    plot_over_time(periods, args.fig_time)

    t = Path(args.tables_dir)
    t.mkdir(parents=True, exist_ok=True)
    pearson.to_csv(t / "economic_correlations.csv")
    periods.to_csv(t / "economic_periods.csv", index=False)
    groups = None
    if not args.skip_models:
        groups = feature_group_comparison(df)
        groups.to_csv(t / "economic_feature_groups.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("Pearson:\n", pearson, "\n\nSpearman:\n", spearman, "\n\nVIF:\n", v,
              "\n\nEta² by derived year-month:\n", eta, "\n\nWithin-year r with y:\n", within)
        if groups is not None:
            print("\nFeature groups:\n", groups)
    return {"pearson": pearson, "spearman": spearman, "vif": v, "eta2": eta,
            "within": within, "periods": periods, "groups": groups}


if __name__ == "__main__":
    main()
