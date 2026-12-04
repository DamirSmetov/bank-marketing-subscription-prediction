"""DA-05: distributions of the categorical predictors in the Bank Marketing dataset.

For every categorical column it computes level frequencies, rare levels,
`unknown` shares and the target (`y = yes`) rate per level with a 95% Wilson
confidence interval and lift over the base rate. Per feature it also reports a
chi-square test of independence and Cramér's V (association strength).

Usage (from repo root):
    python -m src.analysis.categorical_eda \
        --data data/raw/bank-additional-full.csv

Outputs:
    reports/figures/categorical_distributions/<feature>.png   one per feature
    reports/figures/categorical_distributions/association_overview.png
    reports/tables/categorical_levels.csv     one row per (feature, level)
    reports/tables/categorical_summary.csv    one row per feature

All results are descriptive associations, not causal effects.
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
UNKNOWN = "unknown"
# A level is "rare" if it holds fewer than RARE_MIN_COUNT rows or less than RARE_MIN_SHARE of rows.
RARE_MIN_COUNT = 100
RARE_MIN_SHARE = 0.01

# Natural orders for display (others are sorted by frequency).
LEVEL_ORDER = {
    "month": ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    "day_of_week": ["mon", "tue", "wed", "thu", "fri"],
    "education": ["illiterate", "basic.4y", "basic.6y", "basic.9y", "high.school",
                  "professional.course", "university.degree", "unknown"],
}

COLOR_BAR = "#257de0"
COLOR_UNKNOWN = "#b3b3b3"
COLOR_RARE = "#9ec5f0"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"

LEVEL_COLUMNS = ["feature", "level", "count", "share_pct", "n_yes", "yes_rate_pct",
                 "ci_low_pct", "ci_high_pct", "lift", "is_unknown", "is_rare"]
SUMMARY_COLUMNS = ["feature", "n_levels", "top_level", "top_share_pct", "n_rare_levels",
                   "rare_levels", "pct_unknown", "yes_rate_min_pct", "yes_rate_max_pct",
                   "chi2", "dof", "chi2_p", "cramers_v"]


def categorical_columns(df: pd.DataFrame, target: str = TARGET) -> list[str]:
    """Non-numeric columns except the target (keeps file order)."""
    return [c for c in df.columns if c != target and not pd.api.types.is_numeric_dtype(df[c])]


def _binary_target(df: pd.DataFrame, target: str) -> pd.Series:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in data.")
    y = df[target].astype(str).str.strip().str.lower()
    bad = set(y.unique()) - {POSITIVE, NEGATIVE}
    if bad:
        raise ValueError(f"Unexpected target labels: {sorted(bad)}")
    return (y == POSITIVE).astype(int)


def wilson_ci(k: np.ndarray | int, n: np.ndarray | int, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """95% Wilson score interval for a proportion k/n (works well for small n and extreme rates)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    p = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return np.clip(centre - half, 0, 1), np.clip(centre + half, 0, 1)


def level_table(df: pd.DataFrame, col: str, target: str = TARGET) -> pd.DataFrame:
    """One row per level: frequency, share, yes-rate with CI, lift, unknown/rare flags."""
    y = _binary_target(df, target)
    x = df[col].astype(str).str.strip()
    g = y.groupby(x).agg(count="size", n_yes="sum")
    n = len(x)
    base = y.mean()
    lo, hi = wilson_ci(g["n_yes"].values, g["count"].values)
    out = pd.DataFrame({
        "feature": col,
        "level": g.index,
        "count": g["count"].values.astype(int),
        "share_pct": np.round(100 * g["count"].values / n, 2),
        "n_yes": g["n_yes"].values.astype(int),
        "yes_rate_pct": np.round(100 * g["n_yes"].values / g["count"].values, 2),
        "ci_low_pct": np.round(100 * lo, 2),
        "ci_high_pct": np.round(100 * hi, 2),
        "lift": np.round((g["n_yes"].values / g["count"].values) / base, 2) if base > 0 else np.nan,
        "is_unknown": g.index.str.lower() == UNKNOWN,
        "is_rare": (g["count"].values < RARE_MIN_COUNT) | (g["count"].values / n < RARE_MIN_SHARE),
    })
    order = LEVEL_ORDER.get(col)
    if order and set(out["level"]) <= set(order):
        out["level"] = pd.Categorical(out["level"], categories=order, ordered=True)
        out = out.sort_values("level")
        out["level"] = out["level"].astype(str)
    else:
        out = out.sort_values("count", ascending=False)
    return out.reset_index(drop=True)[LEVEL_COLUMNS]


def association(df: pd.DataFrame, col: str, target: str = TARGET) -> dict:
    """Chi-square test of independence and bias-corrected Cramér's V between `col` and `y`."""
    y = _binary_target(df, target)
    ct = pd.crosstab(df[col].astype(str), y)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return {"chi2": np.nan, "dof": 0, "chi2_p": np.nan, "cramers_v": 0.0}
    chi2, p, dof, _ = stats.chi2_contingency(ct, correction=False)
    n = ct.values.sum()
    r, k = ct.shape
    # Bergsma (2013) bias correction
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_c, k_c = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    v = np.sqrt(phi2 / max(min(r_c - 1, k_c - 1), 1e-12))
    return {"chi2": round(float(chi2), 2), "dof": int(dof), "chi2_p": float(p), "cramers_v": round(float(v), 4)}


def summarize_categorical(df: pd.DataFrame, target: str = TARGET) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (levels table, per-feature summary)."""
    levels, rows = [], []
    for col in categorical_columns(df, target):
        t = level_table(df, col, target)
        levels.append(t)
        top = t.sort_values("count", ascending=False).iloc[0]
        rare = t[t["is_rare"]]
        rows.append({
            "feature": col, "n_levels": len(t),
            "top_level": top["level"], "top_share_pct": top["share_pct"],
            "n_rare_levels": len(rare),
            "rare_levels": ";".join(f"{lv} ({c})" for lv, c in zip(rare["level"], rare["count"])),
            "pct_unknown": float(t.loc[t["is_unknown"], "share_pct"].sum()),
            "yes_rate_min_pct": t["yes_rate_pct"].min(), "yes_rate_max_pct": t["yes_rate_pct"].max(),
            **association(df, col, target),
        })
    lv = pd.concat(levels, ignore_index=True) if levels else pd.DataFrame(columns=LEVEL_COLUMNS)
    summ = pd.DataFrame(rows, columns=SUMMARY_COLUMNS).sort_values("cramers_v", ascending=False)
    return lv, summ.reset_index(drop=True)


# --------------------------------------------------------------------------- plots
def _style(ax, grid_axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def plot_feature(levels: pd.DataFrame, summary_row: dict, base_rate_pct: float, out_path: str | Path) -> Path:
    """Left: level counts. Right: yes-rate per level with 95% CI and the base-rate line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = levels.iloc[::-1].reset_index(drop=True)  # first level on top
    labels = [f"{lv}" + ("  (rare)" if r else "") for lv, r in zip(t["level"], t["is_rare"])]
    colors = [COLOR_UNKNOWN if u else (COLOR_RARE if r else COLOR_BAR) for u, r in zip(t["is_unknown"], t["is_rare"])]
    ypos = np.arange(len(t))

    h = 0.36 * len(t) + 1.6
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, h), dpi=130, sharey=True,
                                   gridspec_kw={"width_ratios": [1, 1.25]})
    ax1.barh(ypos, t["count"], color=colors, height=0.6)
    for i, (c, s) in enumerate(zip(t["count"], t["share_pct"])):
        ax1.text(c + t["count"].max() * 0.01, i, f"{c:,} ({s:.1f}%)", va="center", fontsize=7.5, color=INK)
    ax1.set_xlim(0, t["count"].max() * 1.35)
    ax1.set_yticks(ypos, labels)
    ax1.set_xlabel("rows", color=INK_2, fontsize=8)
    ax1.set_title("Frequency", loc="left", fontsize=9, color=INK)
    ax1.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    _style(ax1)

    rate = t["yes_rate_pct"].values
    err = np.vstack([rate - t["ci_low_pct"].values, t["ci_high_pct"].values - rate])
    ax2.barh(ypos, rate, color=colors, height=0.6)
    ax2.errorbar(rate, ypos, xerr=err, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    ax2.axvline(base_rate_pct, color="#d0453a", linestyle="--", linewidth=1)
    ax2.text(base_rate_pct, len(t) - 0.4, f" base {base_rate_pct:.1f}%", color="#d0453a", fontsize=7.5, va="bottom")
    for i, (r, hi) in enumerate(zip(rate, t["ci_high_pct"].values)):
        ax2.text(hi + 1, i, f"{r:.1f}%", va="center", fontsize=7.5, color=INK)
    ax2.set_xlim(0, min(100, max(t["ci_high_pct"].max() * 1.18, base_rate_pct * 1.5)))
    ax2.set_xlabel("% subscribed (y = yes), with 95% Wilson CI", color=INK_2, fontsize=8)
    ax2.set_title("Target rate", loc="right", fontsize=9, color=INK)
    _style(ax2)

    col = summary_row["feature"]
    fig.suptitle(col, x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    sub = (f"{summary_row['n_levels']} levels  |  unknown {summary_row['pct_unknown']:.1f}%  |  "
           f"rare levels {summary_row['n_rare_levels']}  |  Cramér's V {summary_row['cramers_v']:.3f}  |  "
           "gray = unknown, light blue = rare (<100 rows or <1%)")
    fig.text(0.01, 1 - 0.42 / h, sub, ha="left", va="top", fontsize=7.5, color=INK_2)
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.7 / h, top=1 - 0.95 / h, wspace=0.12)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def plot_association_overview(summary: pd.DataFrame, out_path: str | Path) -> Path:
    """Cramér's V per feature, sorted."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    d = summary.sort_values("cramers_v")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(d) + 1.4), dpi=130)
    ax.barh(d["feature"], d["cramers_v"], color=COLOR_BAR, height=0.6)
    for i, v in enumerate(d["cramers_v"]):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, max(0.05, d["cramers_v"].max() * 1.2))
    ax.set_xlabel("Cramér's V with y (bias-corrected). 0 = no association, 1 = perfect", color=INK_2, fontsize=8)
    _style(ax)
    fig.suptitle("Strength of association between each categorical feature and y", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=INK)
    fig.text(0.01, 0.93, "Association only — not a causal effect. All chi-square p-values listed in the summary table.",
             fontsize=8, color=INK_2, ha="left", va="top")
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.14, top=0.86)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", default="data/raw/bank-additional-full.csv")
    p.add_argument("--target", default=TARGET)
    p.add_argument("--fig-dir", default="reports/figures/categorical_distributions")
    p.add_argument("--levels-table", default="reports/tables/categorical_levels.csv")
    p.add_argument("--summary-table", default="reports/tables/categorical_summary.csv")
    args = p.parse_args(argv)

    df = load_data(args.data)
    levels, summary = summarize_categorical(df, args.target)
    base = 100 * _binary_target(df, args.target).mean()
    fig_dir = Path(args.fig_dir)
    for row in summary.to_dict("records"):
        plot_feature(levels[levels["feature"] == row["feature"]], row, base, fig_dir / f"{row['feature']}.png")
    plot_association_overview(summary, fig_dir / "association_overview.png")

    for path, frame in [(args.levels_table, levels), (args.summary_table, summary)]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 60):
        print(summary.drop(columns=["chi2", "dof"]).to_string(index=False))
    print(f"Saved figures -> {fig_dir}/\nSaved tables -> {args.levels_table}, {args.summary_table}")
    return levels, summary


if __name__ == "__main__":
    main()
