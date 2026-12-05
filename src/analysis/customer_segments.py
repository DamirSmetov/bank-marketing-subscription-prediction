"""DA-07: subscription rates across customer and campaign segments, and outreach patterns.

Every rate is reported with its sample size, a 95% Wilson interval and lift
over the base rate. Groups below `min_n` rows are flagged `small` and are not
used for rankings.

Usage (from repo root):
    python -m src.analysis.customer_segments --data data/raw/bank-additional-full.csv

Outputs:
    reports/tables/customer_segments.csv        one-way and two-way segments
    reports/tables/outreach_by_contact.csv      yes-rate and cumulative capture by contact number
    reports/figures/customer_segments/*.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.categorical_eda import wilson_ci
from src.analysis.target_distribution import load_data
from src.analysis.time_utils import derive_year

TARGET = "y"
MIN_N = 100          # below this a segment is flagged "small"
RANK_MIN_N = 500     # only segments at least this big are ranked as top/bottom

AGE_BINS = [0, 24, 29, 39, 49, 59, 200]
AGE_LABELS = ["<25", "25-29", "30-39", "40-49", "50-59", "60+"]
CAMPAIGN_BINS = [0, 1, 2, 3, 5, 10, 1000]
CAMPAIGN_LABELS = ["1", "2", "3", "4-5", "6-10", "11+"]

ONE_WAY = ["age_band", "job", "marital", "education", "default_status", "housing", "loan",
           "contact", "contacted_before", "poutcome", "previous_band", "campaign_band",
           "month", "day_of_week"]
TWO_WAY = [("age_band", "contact"), ("contacted_before", "campaign_band"), ("poutcome", "contact"),
           ("age_band", "contacted_before"), ("job", "year"), ("contact", "year")]

COLOR = "#257de0"
COLOR_LIGHT = "#9ec5f0"
RED = "#d0453a"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"

SEGMENT_COLUMNS = ["dimension", "segment", "n", "share_pct", "n_yes", "yes_rate_pct",
                   "ci_low_pct", "ci_high_pct", "lift", "small", "year_adj_rate_pct", "year_adj_lift",
                   "year_adj_unstable"]
MIN_CELL_N = 30  # a segment x year cell smaller than this makes the year-adjusted rate unstable


def add_segment_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived grouping columns used in this analysis (raw columns untouched)."""
    out = df.copy()
    y = out[TARGET].astype(str).str.strip().str.lower()
    bad = set(y.unique()) - {"yes", "no"}
    if bad:
        raise ValueError(f"Unexpected target labels: {sorted(bad)}")
    out["y_bin"] = (y == "yes").astype(int)
    out["age_band"] = pd.cut(out["age"], AGE_BINS, labels=AGE_LABELS).astype(str)
    out["campaign_band"] = pd.cut(out["campaign"], CAMPAIGN_BINS, labels=CAMPAIGN_LABELS).astype(str)
    out["previous_band"] = out["previous"].clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3+"})
    out["contacted_before"] = np.where(out["previous"] > 0, "yes", "no")
    out["default_status"] = np.where(out["default"] == "unknown", "unknown", "known (no/yes)")
    out["year"] = derive_year(out).astype(str)
    return out


def segment_rates(df: pd.DataFrame, by: list[str] | str, min_n: int = MIN_N) -> pd.DataFrame:
    """Rates per group of `by` (one or more columns) with n, Wilson CI, lift and a small-sample flag."""
    by = [by] if isinstance(by, str) else list(by)
    base = df["y_bin"].mean()
    g = df.groupby(by, observed=True)["y_bin"].agg(n="size", n_yes="sum").reset_index()
    lo, hi = wilson_ci(g["n_yes"].to_numpy(), g["n"].to_numpy())
    rate = g["n_yes"] / g["n"]
    seg = g[by].astype(str).agg(" | ".join, axis=1)
    return pd.DataFrame({
        "dimension": " x ".join(by),
        "segment": seg,
        "n": g["n"].astype(int),
        "share_pct": (100 * g["n"] / len(df)).round(2),
        "n_yes": g["n_yes"].astype(int),
        "yes_rate_pct": (100 * rate).round(2),
        "ci_low_pct": (100 * lo).round(2),
        "ci_high_pct": (100 * hi).round(2),
        "lift": (rate / base).round(2) if base > 0 else np.nan,
        "small": g["n"] < min_n,
        "year_adj_rate_pct": np.nan, "year_adj_lift": np.nan, "year_adj_unstable": np.nan,
    })[SEGMENT_COLUMNS]


def year_adjusted_rates(df: pd.DataFrame, col: str, min_cell_n: int = MIN_CELL_N) -> pd.DataFrame:
    """Direct standardisation: yes-rate of each segment if it had the same year mix as the whole file.

    The yes-rate rose from ~5% (2008) to ~52% (2010) and segments were sampled very unevenly across
    years, so raw rates partly reflect *when* a segment was called. The adjusted rate removes that
    year-mix effect. A missing segment x year cell gives NaN; cells below `min_cell_n` set `unstable`.
    """
    w = df["year"].value_counts(normalize=True)
    base_adj = float((df.groupby("year")["y_bin"].mean() * w).sum())  # equals the base rate
    rate = df.pivot_table(index=col, columns="year", values="y_bin", aggfunc="mean", observed=True)
    n = df.pivot_table(index=col, columns="year", values="y_bin", aggfunc="size", observed=True)
    adj = (rate[w.index] * w).sum(axis=1, min_count=len(w))
    adj[rate[w.index].isna().any(axis=1)] = np.nan
    return pd.DataFrame({
        "segment": rate.index.astype(str),
        "year_adj_rate_pct": (100 * adj).round(2).to_numpy(),
        "year_adj_lift": (adj / base_adj).round(2).to_numpy(),
        "year_adj_unstable": (n[w.index].fillna(0) < min_cell_n).any(axis=1).to_numpy(),
    })


def all_segments(df: pd.DataFrame, min_n: int = MIN_N) -> pd.DataFrame:
    parts = []
    for c in ONE_WAY:
        if c not in df:
            continue
        t = segment_rates(df, c, min_n)
        if "year" in df and df["year"].nunique() > 1:
            adj = year_adjusted_rates(df, c).set_index("segment")
            for k in ["year_adj_rate_pct", "year_adj_lift", "year_adj_unstable"]:
                t[k] = t["segment"].map(adj[k])
        parts.append(t)
    parts += [segment_rates(df, list(p), min_n) for p in TWO_WAY if all(c in df for c in p)]
    return pd.concat(parts, ignore_index=True)


def rank_segments(seg: pd.DataFrame, k: int = 10, rank_min_n: int = RANK_MIN_N,
                  one_way_only: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Top and bottom k segments by yes-rate among segments with at least `rank_min_n` rows."""
    s = seg[seg["n"] >= rank_min_n]
    if one_way_only:
        s = s[~s["dimension"].str.contains(" x ")]
    s = s[~s["dimension"].isin(["month", "year"])]  # period markers, see DA-06
    return (s.sort_values("yes_rate_pct", ascending=False).head(k).reset_index(drop=True),
            s.sort_values("yes_rate_pct").head(k).reset_index(drop=True))


def outreach_by_contact(df: pd.DataFrame, cap: int = 10) -> pd.DataFrame:
    """For each value of `campaign` (capped): calls, yes-rate, and share of all subscriptions reached.

    `campaign` = number of contacts in this campaign *including* the last one, so a row with
    campaign = k is a client whose campaign ended after k calls.
    """
    c = df["campaign"].clip(upper=cap)
    g = df.groupby(c)["y_bin"].agg(n="size", n_yes="sum")
    g.index = [str(i) if i < cap else f"{cap}+" for i in g.index]
    lo, hi = wilson_ci(g["n_yes"].to_numpy(), g["n"].to_numpy())
    g["yes_rate_pct"] = (100 * g["n_yes"] / g["n"]).round(2)
    g["ci_low_pct"], g["ci_high_pct"] = (100 * lo).round(2), (100 * hi).round(2)
    g["cum_share_of_yes_pct"] = (100 * g["n_yes"].cumsum() / g["n_yes"].sum()).round(1)
    g["cum_share_of_clients_pct"] = (100 * g["n"].cumsum() / g["n"].sum()).round(1)
    # Total calls spent on clients who ended at k contacts = k * n (approximation for the cap bucket)
    calls = np.array([int(i.rstrip("+")) for i in g.index]) * g["n"].to_numpy()
    g["calls_per_yes"] = np.round(calls / g["n_yes"].replace(0, np.nan).to_numpy(), 1)
    return g.reset_index(names="contacts_in_campaign")


# --------------------------------------------------------------------------- plots
def _style(ax, axis="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis=axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def plot_ranked(top: pd.DataFrame, bottom: pd.DataFrame, base_pct: float, out_path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    d = pd.concat([bottom.iloc[::-1], top.iloc[::-1]], ignore_index=True)
    colors = [COLOR_LIGHT] * len(bottom) + [COLOR] * len(top)
    labels = [f"{dim} = {seg}" for dim, seg in zip(d["dimension"], d["segment"])]
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(10, 0.34 * len(d) + 1.6), dpi=130)
    ax.barh(y, d["yes_rate_pct"], color=colors, height=0.62)
    err = np.vstack([d["yes_rate_pct"] - d["ci_low_pct"], d["ci_high_pct"] - d["yes_rate_pct"]])
    ax.errorbar(d["yes_rate_pct"], y, xerr=err, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    adj_x = d["year_adj_rate_pct"].fillna(0) if "year_adj_rate_pct" in d else pd.Series(0, index=d.index)
    for i, (r, hi, n, a) in enumerate(zip(d["yes_rate_pct"], d["ci_high_pct"], d["n"], adj_x)):
        ax.text(max(hi, a) + 1.2, i, f"{r:.1f}%  (n={n:,})", va="center", fontsize=7.5, color=INK)
    if "year_adj_rate_pct" in d and d["year_adj_rate_pct"].notna().any():
        ax.plot(d["year_adj_rate_pct"], y, "D", color="#f0a32a", markersize=5, markeredgecolor=INK,
                markeredgewidth=0.5, label="year-adjusted rate (same 2008/09/10 mix as whole file)")
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.axvline(base_pct, color=RED, linestyle="--", linewidth=1)
    ax.text(base_pct, len(d) - 0.3, f" base {base_pct:.1f}%", color=RED, fontsize=8, va="bottom")
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlim(0, d["ci_high_pct"].max() * 1.3)
    ax.set_xlabel("% subscribed (95% Wilson CI)", color=INK_2, fontsize=8)
    _style(ax)
    fig.suptitle(f"Highest and lowest subscription rates — segments with n ≥ {RANK_MIN_N:,}",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.text(0.01, 1 - 0.55 / (0.34 * len(d) + 1.6), "Dark = top, light = bottom. Month/year excluded "
             "(period markers). Associations, not causes.", fontsize=8, color=INK_2, ha="left")
    fig.subplots_adjust(left=0.3, right=0.97, top=1 - 1.0 / (0.34 * len(d) + 1.6),
                        bottom=0.6 / (0.34 * len(d) + 1.6))
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def plot_heatmap(df: pd.DataFrame, rows: str, cols: str, out_path: str | Path,
                 row_order: list[str] | None = None, min_n: int = MIN_N) -> Path:
    """Yes-rate heatmap for a two-way segment; cells below `min_n` are hatched and greyed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rate = df.pivot_table(index=rows, columns=cols, values="y_bin", aggfunc="mean", observed=True) * 100
    n = df.pivot_table(index=rows, columns=cols, values="y_bin", aggfunc="size", observed=True)
    if row_order:
        keep = [r for r in row_order if r in rate.index]
        rate, n = rate.loc[keep], n.loc[keep]
    fig, ax = plt.subplots(figsize=(1.5 * rate.shape[1] + 3, 0.5 * rate.shape[0] + 1.8), dpi=130)
    show = np.ma.array(rate.to_numpy(), mask=(n.fillna(0).to_numpy() < min_n))
    cmap = plt.get_cmap("Blues").with_extremes(bad="#f2f2f2")
    ax.imshow(show, cmap=cmap, vmin=0, vmax=max(40, np.nanmax(rate.to_numpy())), aspect="auto")
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            r, k = rate.iat[i, j], n.iat[i, j]
            if np.isnan(r):
                continue
            small = k < min_n
            ax.text(j, i, f"{r:.1f}%\nn={int(k):,}" + (" (small)" if small else ""), ha="center", va="center",
                    fontsize=7.5, color=INK_2 if small else ("white" if r > 25 else INK))
    ax.set_xticks(range(rate.shape[1]), rate.columns, fontsize=8)
    ax.set_yticks(range(rate.shape[0]), rate.index, fontsize=8)
    ax.set_xlabel(cols, color=INK_2, fontsize=8)
    ax.set_ylabel(rows, color=INK_2, fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=INK)
    fig.suptitle(f"Subscription rate by {rows} × {cols}", x=0.01, ha="left", fontsize=11,
                 fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def plot_outreach(outreach: pd.DataFrame, out_path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    o = outreach
    x = np.arange(len(o))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), dpi=130)
    ax1.bar(x, o["yes_rate_pct"], color=COLOR, width=0.65)
    err = np.vstack([o["yes_rate_pct"] - o["ci_low_pct"], o["ci_high_pct"] - o["yes_rate_pct"]])
    ax1.errorbar(x, o["yes_rate_pct"], yerr=err, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    for i, (r, n) in enumerate(zip(o["yes_rate_pct"], o["n"])):
        ax1.text(i, r + 1.2, f"{r:.1f}%", ha="center", fontsize=7, color=INK)
        ax1.text(i, -2.2, f"n={n:,}", ha="center", fontsize=6, color=INK_2, rotation=0)
    ax1.set_xticks(x, o["contacts_in_campaign"], fontsize=8)
    ax1.set_ylim(-4, o["ci_high_pct"].max() + 5)
    ax1.set_xlabel("contacts in this campaign (campaign)", color=INK_2, fontsize=8)
    ax1.set_ylabel("% subscribed", color=INK_2, fontsize=8)
    ax1.set_title("Yes-rate by number of contacts", loc="left", fontsize=9, color=INK)
    _style(ax1, "y")

    ax2.plot(x, o["cum_share_of_yes_pct"], marker="o", color=COLOR, label="share of all subscriptions")
    ax2.plot(x, o["cum_share_of_clients_pct"], marker="s", color="#9e9e9e", label="share of all clients")
    for i, v in enumerate(o["cum_share_of_yes_pct"]):
        ax2.text(i, v + 2.5, f"{v:.0f}%", ha="center", fontsize=7, color=COLOR)
    ax2.set_xticks(x, o["contacts_in_campaign"], fontsize=8)
    ax2.set_ylim(0, 110)
    ax2.set_xlabel("campaign ≤ k", color=INK_2, fontsize=8)
    ax2.set_ylabel("cumulative %", color=INK_2, fontsize=8)
    ax2.set_title("Cumulative share reached by contact k", loc="left", fontsize=9, color=INK)
    ax2.legend(fontsize=8, frameon=False, loc="lower right")
    _style(ax2, "y")
    fig.suptitle("Outreach intensity: more calls, lower yield", x=0.01, ha="left", fontsize=11,
                 fontweight="bold", color=INK)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.15, top=0.82, wspace=0.22)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", default="data/raw/bank-additional-full.csv")
    p.add_argument("--fig-dir", default="reports/figures/customer_segments")
    p.add_argument("--tables-dir", default="reports/tables")
    args = p.parse_args(argv)

    df = add_segment_columns(load_data(args.data))
    seg = all_segments(df)
    top, bottom = rank_segments(seg)
    outreach = outreach_by_contact(df)
    base = 100 * df["y_bin"].mean()

    f = Path(args.fig_dir)
    plot_ranked(top, bottom, base, f / "top_bottom_segments.png")
    plot_heatmap(df, "age_band", "contact", f / "age_band_x_contact.png", AGE_LABELS)
    plot_heatmap(df, "campaign_band", "contacted_before", f / "campaign_x_contacted_before.png", CAMPAIGN_LABELS)
    plot_heatmap(df, "poutcome", "contact", f / "poutcome_x_contact.png", ["nonexistent", "failure", "success"])
    plot_outreach(outreach, f / "outreach_by_contact.png")

    t = Path(args.tables_dir)
    t.mkdir(parents=True, exist_ok=True)
    seg.to_csv(t / "customer_segments.csv", index=False)
    outreach.to_csv(t / "outreach_by_contact.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("Top:\n", top, "\n\nBottom:\n", bottom, "\n\nOutreach:\n", outreach)
    return {"segments": seg, "top": top, "bottom": bottom, "outreach": outreach}


if __name__ == "__main__":
    main()
