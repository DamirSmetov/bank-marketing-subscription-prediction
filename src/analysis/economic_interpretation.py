"""DA-08: interpret the macro-economic findings against the project research questions.

DA-06 showed that the five macro indicators are period markers. This script adds the evidence
needed to answer the research questions about them:

  1. Composition: how much of the 2008 -> 2010 rise in the yes-rate is explained by *who* was
     called (client / campaign mix), and how much is left for the period itself
     (economy + campaign strategy + anything else that changed by month)?
  2. Period level: with only 26 distinct macro snapshots, how strong is the link between the
     indicators and the yes-rate when each period counts once (the honest sample size)?
  3. Mix shift: which client / campaign groups became more common over time?

Usage (from repo root):
    python -m src.analysis.economic_interpretation --data data/raw/bank-additional-full.csv

Outputs:
    reports/tables/economic_interpretation_years.csv    observed vs mix-expected yes-rate per year
    reports/tables/economic_interpretation_periods.csv  the same per year-month + macro medians
    reports/tables/economic_interpretation_mix.csv      share of key groups per year
    reports/tables/economic_interpretation_period_assoc.csv  period-level Spearman (indicators vs calendar)
    reports/figures/economic_interpretation.png         observed vs mix-expected rate per period

All results are associations. "Mix-expected" uses a model of client/campaign features only
(no macro, no month, no year), so it cannot separate the economy from other period changes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.analysis.economic_analysis import MACRO, add_helpers
from src.analysis.target_distribution import load_data

# Client / campaign features known before the call. Excluded on purpose:
# duration (leakage), macro indicators and month (period markers, DA-05/DA-06).
MIX_NUMERIC = ["age", "campaign", "previous", "pdays_recorded"]
MIX_CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
                   "contact", "day_of_week", "poutcome"]

# Groups whose share of calls is tracked per year (label -> boolean rule).
MIX_GROUPS = {
    "contact = cellular": lambda d: d["contact"] == "cellular",
    "poutcome = success": lambda d: d["poutcome"] == "success",
    "contacted before (previous > 0)": lambda d: d["previous"] > 0,
    "age 60+": lambda d: d["age"] >= 60,
    "age < 25": lambda d: d["age"] < 25,
    "job = retired or student": lambda d: d["job"].isin(["retired", "student"]),
    "job = blue-collar": lambda d: d["job"] == "blue-collar",
    "default = unknown": lambda d: d["default"] == "unknown",
    "campaign >= 4 contacts": lambda d: d["campaign"] >= 4,
}

INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
COLOR_OBS = "#257de0"
COLOR_EXP = "#9a9a9a"


def logit(p: np.ndarray | float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# --------------------------------------------------------------------------- composition
def fit_mix_model(train: pd.DataFrame):
    """Logistic regression on client/campaign features only (no class weights -> calibrated mean)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    pre = ColumnTransformer([
        ("num", StandardScaler(), MIX_NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), MIX_CATEGORICAL),
    ])
    model = make_pipeline(pre, LogisticRegression(max_iter=3000))
    model.fit(train[MIX_NUMERIC + MIX_CATEGORICAL], train["y_bin"])
    return model


def mix_expected(df: pd.DataFrame, reference_year: int) -> pd.Series:
    """Expected yes-probability of every row if it behaved like clients of `reference_year`.

    The model is fitted on `reference_year` only and applied to all rows. Averaging it inside a
    later year answers: "what yes-rate would this year's mix of clients give under the reference
    year's conditions?". The gap to the observed rate is the period effect.
    """
    ref = df[df["year"] == reference_year]
    if ref["y_bin"].nunique() < 2:
        raise ValueError(f"Reference year {reference_year} needs both classes.")
    model = fit_mix_model(ref)
    proba = model.predict_proba(df[MIX_NUMERIC + MIX_CATEGORICAL])[:, 1]
    return pd.Series(proba, index=df.index, name=f"expected_{reference_year}")


def composition_by_year(df: pd.DataFrame, reference_years: tuple[int, ...] = (2008, 2009)) -> pd.DataFrame:
    """Observed vs mix-expected yes-rate per year, for each reference year.

    `share_explained_by_mix` = (expected - reference observed) / (observed - reference observed):
    the part of the change versus the reference year that the client mix alone reproduces.
    """
    rows = []
    for ref in reference_years:
        exp = mix_expected(df, ref)
        ref_obs = df.loc[df["year"] == ref, "y_bin"].mean()
        for yr, g in df.groupby("year"):
            obs = g["y_bin"].mean()
            e = exp.loc[g.index].mean()
            change = obs - ref_obs
            rows.append({
                "reference_year": ref,
                "year": int(yr),
                "n": len(g),
                "observed_pct": 100 * obs,
                "mix_expected_pct": 100 * e,
                "gap_pp": 100 * (obs - e),
                "log_odds_gap": float(logit(obs) - logit(e)),
                "share_explained_by_mix": (e - ref_obs) / change if abs(change) > 1e-9 else np.nan,
            })
    return pd.DataFrame(rows).round(4)


def period_effects(df: pd.DataFrame, reference_year: int = 2009) -> pd.DataFrame:
    """One row per year-month: n, observed and mix-expected rate, log-odds gap, macro medians.

    Default reference is 2009: it is the only year in which every client group is well represented
    (in 2008 `poutcome = success` is 0.1% of calls, so a 2008-only model cannot price it).
    `time_order` is the month counter (0 = first period) — a pure calendar "placebo" feature.
    """
    exp = mix_expected(df, reference_year)
    d = df.assign(expected=exp)
    g = d.groupby("period", sort=True)
    out = g.agg(year=("year", "first"), n=("y_bin", "size"), observed=("y_bin", "mean"),
                mix_expected=("expected", "mean"), **{c: (c, "median") for c in MACRO})
    out["log_odds_gap"] = logit(out["observed"]) - logit(out["mix_expected"])
    yr, mm = out.index.str[:4].astype(int), out.index.str[5:].astype(int)
    out["time_order"] = (yr - 2008) * 12 + mm - 5
    out["observed_pct"] = 100 * out["observed"]
    out["mix_expected_pct"] = 100 * out["mix_expected"]
    return out.drop(columns=["observed", "mix_expected"]).reset_index().round(4)


# --------------------------------------------------------------------------- period level
def period_level_association(periods: pd.DataFrame, min_n: int = 100, n_boot: int = 2000,
                             seed: int = 42) -> pd.DataFrame:
    """Spearman rho between each indicator and the period yes-rate / period effect, one point per period.

    `time_order` (the calendar itself) is included as a placebo: an indicator is only interesting
    if it beats the calendar. Periods with fewer than `min_n` calls are dropped (unstable rates). `within_year` uses
    year-demeaned values, so it only looks at month-to-month changes inside a year.
    The CI is a percentile bootstrap over periods.
    """
    p = periods[periods["n"] >= min_n].copy()
    rng = np.random.default_rng(seed)
    rows = []
    for c in MACRO + ["time_order"]:
        for target in ("observed_pct", "log_odds_gap"):
            x, y = p[c].to_numpy(), p[target].to_numpy()
            rho, pval = stats.spearmanr(x, y)
            boots = []
            for _ in range(n_boot):
                i = rng.integers(0, len(p), len(p))
                if np.unique(x[i]).size > 2:
                    boots.append(stats.spearmanr(x[i], y[i])[0])
            xd = p[c] - p.groupby("year")[c].transform("mean")
            yd = p[target] - p.groupby("year")[target].transform("mean")
            rho_w, p_w = stats.spearmanr(xd, yd)
            rows.append({
                "feature": c, "target": target, "n_periods": len(p),
                "rho": rho, "ci_low": np.nanpercentile(boots, 2.5), "ci_high": np.nanpercentile(boots, 97.5),
                "p_value": pval, "rho_within_year": rho_w, "p_within_year": p_w,
            })
    return pd.DataFrame(rows).round(4)


# --------------------------------------------------------------------------- mix shift
def mix_shift(df: pd.DataFrame) -> pd.DataFrame:
    """Share (%) of calls in each tracked group, per year, plus the yes-rate per year."""
    out = {}
    for yr, g in df.groupby("year"):
        col = {label: 100 * rule(g).mean() for label, rule in MIX_GROUPS.items()}
        col["yes rate"] = 100 * g["y_bin"].mean()
        col["calls"] = len(g)
        out[int(yr)] = col
    return pd.DataFrame(out).round(1)


# --------------------------------------------------------------------------- plot
def plot_periods(periods: pd.DataFrame, out_path: str | Path, min_n: int = 100) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p = periods.reset_index(drop=True)
    x = np.arange(len(p))
    small = p["n"] < min_n

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.6), dpi=130, sharex=True,
                                   gridspec_kw={"height_ratios": [1.35, 1]})
    ax1.plot(x, p["observed_pct"], marker="o", ms=4, color=COLOR_OBS, label="observed yes-rate")
    ax1.plot(x, p["mix_expected_pct"], marker="s", ms=3.5, color=COLOR_EXP,
             label="expected from client mix (2009 behaviour)")
    ax1.scatter(x[small], p.loc[small, "observed_pct"], s=60, facecolors="none", edgecolors=INK_2,
                zorder=5, label=f"fewer than {min_n} calls (unstable)")
    ax1.set_ylabel("% y = yes", color=INK_2, fontsize=8)
    ax1.set_title("Observed vs mix-expected yes-rate per derived month", loc="left", fontsize=10, color=INK)
    ax1.legend(fontsize=8, frameon=False, loc="upper left")

    ax2.plot(x, p["euribor3m"], marker="o", ms=3, color=COLOR_OBS)
    ax2.set_ylabel("euribor3m, % (median)", color=INK_2, fontsize=8)
    ax2.set_title("euribor3m per derived month", loc="left", fontsize=10, color=INK)
    ax2.set_xticks(x, p["period"], rotation=60, ha="right", fontsize=7)

    for ax in (ax1, ax2):
        ax.tick_params(length=0, colors=INK_2, labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
    fig.suptitle("The client mix explains part of the rise; the rest belongs to the period",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.925, "Gap between the lines = period effect (economy, campaign strategy and other "
             "month-level changes together; they cannot be separated).", fontsize=8.5, color=INK_2)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.14, top=0.86, hspace=0.32)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", default="data/raw/bank-additional-full.csv")
    p.add_argument("--fig", default="reports/figures/economic_interpretation.png")
    p.add_argument("--tables-dir", default="reports/tables")
    args = p.parse_args(argv)

    df = add_helpers(load_data(args.data))
    years = composition_by_year(df)
    periods = period_effects(df)
    assoc = period_level_association(periods)
    mix = mix_shift(df)
    plot_periods(periods, args.fig)

    t = Path(args.tables_dir)
    t.mkdir(parents=True, exist_ok=True)
    years.to_csv(t / "economic_interpretation_years.csv", index=False)
    periods.to_csv(t / "economic_interpretation_periods.csv", index=False)
    mix.to_csv(t / "economic_interpretation_mix.csv")

    assoc.to_csv(t / "economic_interpretation_period_assoc.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("Observed vs mix-expected by year:\n", years, "\n\nPeriod-level Spearman:\n", assoc,
              "\n\nMix shift by year (% of calls):\n", mix)
    return {"years": years, "periods": periods, "association": assoc, "mix": mix}


if __name__ == "__main__":
    main()
