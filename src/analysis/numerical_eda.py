"""DA-04: distributions of the numerical predictors in the Bank Marketing dataset.

For every numerical column it computes range, quartiles, skewness, kurtosis,
IQR outliers and target-wise differences (`y = yes` vs `y = no`), saves one
figure per feature plus two overview figures, and writes a summary table that
`reports/findings/numerical_eda.md` quotes from.

Usage (from repo root):
    python -m src.analysis.numerical_eda \
        --data data/raw/bank-additional-full.csv

Outputs:
    reports/figures/numerical_distributions/<feature>.png   one per feature
    reports/figures/numerical_distributions/overview.png    all histograms
    reports/figures/numerical_distributions/target_separation.png
    reports/tables/numerical_summary.csv                     one row per feature

Notes:
    * `pdays = 999` is a sentinel ("no previous contact"), not a number of days.
      Its statistics are reported on the real values only (sentinel share listed).
    * `duration` is post-call (leakage). It is described here but flagged.
    * Everything is descriptive: differences between classes are associations,
      not causes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.analysis.target_distribution import load_data

TARGET = "y"
POSITIVE = "yes"
NEGATIVE = "no"
SENTINELS = {"pdays": 999}
LEAKAGE = {"duration"}
MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]

COLOR_YES = "#257de0"
COLOR_NO = "#9e9e9e"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"

SUMMARY_COLUMNS = [
    "feature", "group", "n", "n_unique", "min", "q1", "median", "q3", "max",
    "mean", "std", "skew", "kurtosis", "iqr_lower_fence", "iqr_upper_fence",
    "n_outliers_iqr", "pct_outliers_iqr", "sentinel_value", "n_sentinel",
    "pct_sentinel", "median_no", "median_yes", "mean_no", "mean_yes",
    "auc_yes_vs_no", "mannwhitney_p", "flags",
]


def numerical_columns(df: pd.DataFrame, target: str = TARGET) -> list[str]:
    """Numeric columns except the target (keeps file order)."""
    return [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]


def _group(col: str) -> str:
    if col in LEAKAGE:
        return "leakage (post-call)"
    if col in MACRO:
        return "macro context"
    if col in ("campaign", "pdays", "previous"):
        return "campaign history"
    return "client"


def _binary_target(df: pd.DataFrame, target: str) -> pd.Series:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in data.")
    y = df[target].astype(str).str.strip().str.lower()
    bad = set(y.unique()) - {POSITIVE, NEGATIVE}
    if bad:
        raise ValueError(f"Unexpected target labels: {sorted(bad)}")
    return (y == POSITIVE).astype(int)


def _valid_values(s: pd.Series, col: str) -> pd.Series:
    """Drop NaN and the sentinel (if the column has one)."""
    s = s.dropna()
    if col in SENTINELS:
        s = s[s != SENTINELS[col]]
    return s


def summarize_feature(df: pd.DataFrame, col: str, target: str = TARGET) -> dict:
    """All statistics for one numerical feature (sentinel excluded from the numbers)."""
    y = _binary_target(df, target)
    raw = df[col]
    n_total = len(raw)
    valid_mask = raw.notna()
    n_sent = 0
    if col in SENTINELS:
        sent_mask = raw == SENTINELS[col]
        n_sent = int(sent_mask.sum())
        valid_mask &= ~sent_mask
    s = raw[valid_mask].astype(float)
    ys = y[valid_mask]
    if s.empty:
        raise ValueError(f"Column '{col}' has no valid numeric values.")

    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((s < lo) | (s > hi)).sum())

    s_yes, s_no = s[ys == 1], s[ys == 0]
    auc = p = np.nan
    if len(s_yes) and len(s_no):
        u, p = stats.mannwhitneyu(s_yes, s_no, alternative="two-sided")
        auc = u / (len(s_yes) * len(s_no))  # P(value_yes > value_no) + 0.5·ties

    flags = []
    if col in LEAKAGE:
        flags.append("leakage_post_call")
    if col in SENTINELS:
        flags.append(f"sentinel_{SENTINELS[col]}")
    if col in MACRO:
        flags.append("macro_context")
    sk = float(stats.skew(s, bias=False)) if len(s) > 2 else np.nan
    if not np.isnan(sk) and abs(sk) >= 1:
        flags.append("highly_skewed")
    if s.nunique() <= 30:
        flags.append("few_distinct_values")

    return {
        "feature": col, "group": _group(col), "n": int(len(s)), "n_unique": int(s.nunique()),
        "min": float(s.min()), "q1": float(q1), "median": float(med), "q3": float(q3),
        "max": float(s.max()), "mean": round(float(s.mean()), 4), "std": round(float(s.std()), 4),
        "skew": round(sk, 3), "kurtosis": round(float(stats.kurtosis(s, bias=False)), 3) if len(s) > 3 else np.nan,
        "iqr_lower_fence": round(float(lo), 4), "iqr_upper_fence": round(float(hi), 4),
        "n_outliers_iqr": n_out, "pct_outliers_iqr": round(100 * n_out / len(s), 2),
        "sentinel_value": SENTINELS.get(col, np.nan), "n_sentinel": n_sent,
        "pct_sentinel": round(100 * n_sent / n_total, 2),
        "median_no": float(s_no.median()) if len(s_no) else np.nan,
        "median_yes": float(s_yes.median()) if len(s_yes) else np.nan,
        "mean_no": round(float(s_no.mean()), 4) if len(s_no) else np.nan,
        "mean_yes": round(float(s_yes.mean()), 4) if len(s_yes) else np.nan,
        "auc_yes_vs_no": round(float(auc), 4) if not np.isnan(auc) else np.nan,
        "mannwhitney_p": float(p) if not np.isnan(p) else np.nan,
        "flags": ";".join(flags),
    }


def summarize_numerical(df: pd.DataFrame, target: str = TARGET) -> pd.DataFrame:
    rows = [summarize_feature(df, c, target) for c in numerical_columns(df, target)]
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def yes_rate_by_quantile_bin(df: pd.DataFrame, col: str, target: str = TARGET, q: int = 5) -> pd.DataFrame:
    """Yes-rate per quantile bin (ties merged), used in the findings for 'shape' of the link."""
    y = _binary_target(df, target)
    s = df[col]
    mask = s.notna()
    if col in SENTINELS:
        mask &= s != SENTINELS[col]
    bins = pd.qcut(s[mask], q=q, duplicates="drop")
    out = y[mask].groupby(bins, observed=True).agg(n="size", yes_rate="mean")
    out["yes_rate"] = (100 * out["yes_rate"]).round(2)
    return out.reset_index().rename(columns={col: "bin"})


# --------------------------------------------------------------------------- plots
def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def plot_feature(df: pd.DataFrame, col: str, summary: dict, out_path: str | Path, target: str = TARGET) -> Path:
    """Left: class-normalised histogram (yes vs no). Right: box plot by class."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    y = _binary_target(df, target)
    s = df[col]
    mask = s.notna()
    if col in SENTINELS:
        mask &= s != SENTINELS[col]
    s, y = s[mask].astype(float), y[mask]

    # Clip long right tails at the 99th percentile for readability (stated in the subtitle).
    clip_hi = None
    if summary["skew"] is not None and not np.isnan(summary["skew"]) and summary["skew"] > 2:
        clip_hi = float(s.quantile(0.99))
    view = s.clip(upper=clip_hi) if clip_hi is not None else s

    n_unique = view.nunique()
    if n_unique <= 30:
        # Discrete: bars at each distinct value, share within each class.
        vals = np.sort(view.unique())
        width = (np.min(np.diff(vals)) if len(vals) > 1 else 1.0) * 0.4
        share_no = view[y == 0].value_counts(normalize=True).reindex(vals, fill_value=0)
        share_yes = view[y == 1].value_counts(normalize=True).reindex(vals, fill_value=0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), dpi=130,
                                   gridspec_kw={"width_ratios": [2.2, 1]})
    if n_unique <= 30:
        ax1.bar(vals - width / 2, 100 * share_no.values, width=width, color=COLOR_NO, label="no")
        ax1.bar(vals + width / 2, 100 * share_yes.values, width=width, color=COLOR_YES, label="yes")
    else:
        bins = np.histogram_bin_edges(view, bins=40)
        ax1.hist(view[y == 0], bins=bins, weights=np.full((y == 0).sum(), 100 / max((y == 0).sum(), 1)),
                 color=COLOR_NO, alpha=0.65, label="no")
        ax1.hist(view[y == 1], bins=bins, weights=np.full((y == 1).sum(), 100 / max((y == 1).sum(), 1)),
                 color=COLOR_YES, alpha=0.65, label="yes")
    ax1.set_ylabel("% of rows within class", color=INK_2, fontsize=8)
    ax1.set_xlabel(col + (" (clipped at p99)" if clip_hi is not None else ""), color=INK_2, fontsize=8)
    ax1.legend(title="y", fontsize=8, title_fontsize=8, frameon=False)
    _style(ax1)

    bp = ax2.boxplot([view[y == 0], view[y == 1]], tick_labels=["no", "yes"], widths=0.5,
                     patch_artist=True, showfliers=True,
                     flierprops={"marker": ".", "markersize": 2, "alpha": 0.3, "markeredgecolor": INK_2},
                     medianprops={"color": INK, "linewidth": 1.5})
    for patch, c in zip(bp["boxes"], [COLOR_NO, COLOR_YES]):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax2.set_xlabel("y", color=INK_2, fontsize=8)
    _style(ax2)

    title = f"{col}"
    if col in LEAKAGE:
        title += "  — post-call, leakage (EDA only)"
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    sub = (f"n = {summary['n']:,}  |  range {summary['min']:g} – {summary['max']:g}  |  "
           f"skew {summary['skew']:.2f}  |  IQR outliers {summary['pct_outliers_iqr']:.1f}%  |  "
           f"median no / yes = {summary['median_no']:g} / {summary['median_yes']:g}  |  "
           f"AUC {summary['auc_yes_vs_no']:.2f}")
    if summary["n_sentinel"]:
        sub += f"\n{summary['n_sentinel']:,} rows with sentinel {summary['sentinel_value']:g} "\
               f"({summary['pct_sentinel']:.1f}%) excluded from this plot"
    fig.text(0.01, 0.885 if summary["n_sentinel"] else 0.9, sub, ha="left", va="top", fontsize=7.5, color=INK_2)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14, top=0.74 if summary["n_sentinel"] else 0.8, wspace=0.18)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def plot_overview(df: pd.DataFrame, cols: list[str], out_path: str | Path) -> Path:
    """Small-multiples histogram of every numerical feature (all rows, sentinel removed)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ncols = 4
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 2.4 * nrows), dpi=120)
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, cols):
        s = _valid_values(df[col], col)
        ax.hist(s, bins=40, color=COLOR_YES, alpha=0.8)
        name = col + (" (999 removed)" if col in SENTINELS else "") + (" [leakage]" if col in LEAKAGE else "")
        ax.set_title(name, fontsize=9, color=INK, loc="left")
        _style(ax)
    for ax in axes[len(cols):]:
        ax.axis("off")
    fig.suptitle("Numerical features — distributions (all rows)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.subplots_adjust(top=1 - 0.5 / (2.4 * nrows))
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def plot_target_separation(summary: pd.DataFrame, out_path: str | Path) -> Path:
    """Bar chart of the AUC of each single feature (0.5 = no separation)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    d = summary[["feature", "auc_yes_vs_no"]].copy()
    d["strength"] = (d["auc_yes_vs_no"] - 0.5).abs()
    d = d.sort_values("strength")
    colors = [COLOR_NO if f in LEAKAGE else COLOR_YES for f in d["feature"]]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(d) + 1.2), dpi=130)
    ax.barh(d["feature"], d["auc_yes_vs_no"] - 0.5, left=0.5, color=colors, height=0.6)
    ax.axvline(0.5, color=INK_2, linewidth=0.8)
    for i, (f, a) in enumerate(zip(d["feature"], d["auc_yes_vs_no"])):
        ax.text(a + (0.006 if a >= 0.5 else -0.006), i, f"{a:.2f}", va="center",
                ha="left" if a >= 0.5 else "right", fontsize=8, color=INK)
    ax.set_xlim(0.15, 0.95)
    ax.set_xlabel("AUC of the raw feature (yes vs no). >0.5: higher values in 'yes'; <0.5: lower values in 'yes'",
                  color=INK_2, fontsize=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    fig.suptitle("How well does each numerical feature separate yes from no?", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=INK)
    fig.text(0.01, 0.93, "Gray = duration (post-call leakage). pdays computed on non-999 rows only.",
             fontsize=8, color=INK_2, ha="left", va="top")
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.12, top=0.86)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", default="data/raw/bank-additional-full.csv")
    p.add_argument("--target", default=TARGET)
    p.add_argument("--fig-dir", default="reports/figures/numerical_distributions")
    p.add_argument("--table", default="reports/tables/numerical_summary.csv")
    args = p.parse_args(argv)

    df = load_data(args.data)
    summary = summarize_numerical(df, args.target)
    fig_dir = Path(args.fig_dir)
    for _, row in summary.iterrows():
        plot_feature(df, row["feature"], row.to_dict(), fig_dir / f"{row['feature'].replace('.', '_')}.png", args.target)
    plot_overview(df, list(summary["feature"]), fig_dir / "overview.png")
    plot_target_separation(summary, fig_dir / "target_separation.png")

    Path(args.table).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.table, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary[["feature", "min", "median", "max", "skew", "pct_outliers_iqr",
                       "median_no", "median_yes", "auc_yes_vs_no"]].to_string(index=False))
    print(f"Saved figures -> {fig_dir}/\nSaved table -> {args.table}")
    return summary


if __name__ == "__main__":
    main()
