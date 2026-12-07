"""DA-09: statistical significance of selected feature–target relationships.

Selected relationships = the groups and features that DA-04/05/07 and the final model's
explanations (SHAP) put forward, plus three negative controls (housing, loan, a weekday).

For every binary contrast (group vs reference):
  * yes-rate of each side with 95% Wilson CI;
  * risk difference (percentage points) with Newcombe hybrid-score 95% CI;
  * odds ratio with Woolf 95% CI, Pearson chi-square p (Fisher exact if any expected count < 5);
  * **year-stratified** analysis (2008 / 2009 / 2010 from row order): Mantel–Haenszel odds ratio
    with Robins–Breslow–Greenland 95% CI, Cochran–Mantel–Haenszel test, the year-standardised
    risk difference, and the Breslow–Day test of whether the OR differs between years. This removes the year-mix confounding shown in DA-02/06/07.
For selected numeric features: Mann–Whitney U (AUC + rank-biserial effect size, Hanley–McNeil CI)
and the year-stratified van Elteren test.

Multiple comparisons: all tests form one family; p-values are adjusted with Holm (family-wise
error) and Benjamini–Hochberg (false discovery rate), separately for the raw and the
year-stratified tests.

Usage (from repo root):
    python -m src.analysis.statistical_analysis --data data/raw/bank-additional-full.csv

Outputs:
    reports/tables/statistical_tests.csv          one row per contrast / numeric feature
    reports/tables/statistical_tests_by_year.csv  per-year odds ratios of every contrast
    reports/figures/statistical_effects.png       raw vs year-adjusted odds ratios with CIs
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from src.analysis.categorical_eda import wilson_ci
from src.analysis.economic_analysis import add_helpers
from src.analysis.target_distribution import load_data

Mask = Callable[[pd.DataFrame], pd.Series]

# label -> (source / reason, group rule, reference rule). Reference = the comparison group.
CONTRASTS: dict[str, tuple[str, Mask, Mask]] = {
    "poutcome = success vs other": (
        "DA-05 strongest, SHAP", lambda d: d["poutcome"] == "success", lambda d: d["poutcome"] != "success"),
    "poutcome = failure vs nonexistent": (
        "DA-07 reversal", lambda d: d["poutcome"] == "failure", lambda d: d["poutcome"] == "nonexistent"),
    "contacted before (previous > 0) vs never": (
        "DA-04/07", lambda d: d["previous"] > 0, lambda d: d["previous"] == 0),
    "contact = cellular vs telephone": (
        "DA-05, SHAP", lambda d: d["contact"] == "cellular", lambda d: d["contact"] == "telephone"),
    "age 60+ vs 25–59": (
        "DA-07", lambda d: d["age"] >= 60, lambda d: d["age"].between(25, 59)),
    "age < 25 vs 25–59": (
        "DA-07", lambda d: d["age"] < 25, lambda d: d["age"].between(25, 59)),
    "job = retired vs other": (
        "DA-05/07", lambda d: d["job"] == "retired", lambda d: d["job"] != "retired"),
    "job = student vs other": (
        "DA-05/07", lambda d: d["job"] == "student", lambda d: d["job"] != "student"),
    "job = blue-collar vs other": (
        "DA-05/07", lambda d: d["job"] == "blue-collar", lambda d: d["job"] != "blue-collar"),
    "default = unknown vs no": (
        "DA-05/07", lambda d: d["default"] == "unknown", lambda d: d["default"] == "no"),
    "education = university.degree vs other": (
        "DA-05/07", lambda d: d["education"] == "university.degree",
        lambda d: d["education"] != "university.degree"),
    "campaign >= 6 vs 1–5 contacts": (
        "DA-04/07", lambda d: d["campaign"] >= 6, lambda d: d["campaign"] <= 5),
    "housing = yes vs no (expected weak)": (
        "DA-05 weak (control)", lambda d: d["housing"] == "yes", lambda d: d["housing"] == "no"),
    "loan = yes vs no (expected weak)": (
        "DA-05 weak (control)", lambda d: d["loan"] == "yes", lambda d: d["loan"] == "no"),
    "day_of_week = mon vs other (expected weak)": (
        "DA-05 weak (control)", lambda d: d["day_of_week"] == "mon", lambda d: d["day_of_week"] != "mon"),
}

# Numeric features tested row by row. Macro indicators are included only to show why a row-level
# test is wrong for them (26 period values, not 41k independent ones — see DA-08 period-level test).
NUMERIC = {
    "age": "DA-04",
    "campaign": "DA-04/07",
    "previous": "DA-04",
    "euribor3m (row-level, invalid)": "DA-06, SHAP",
    "nr.employed (row-level, invalid)": "DA-06, SHAP",
}

# Practical-relevance rule: an effect is "relevant" if the year-adjusted risk difference is at
# least 2 percentage points AND the Mantel–Haenszel OR is outside [0.8, 1.25].
MIN_RD_PP = 2.0
OR_BAND = (0.8, 1.25)
AUC_BAND = (0.45, 0.55)

INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
COLOR_RAW = "#9ec5f0"
COLOR_ADJ = "#257de0"


# --------------------------------------------------------------------------- 2x2 helpers
def newcombe_rd_ci(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Risk difference p1 - p2 with Newcombe's hybrid-score (method 10) 95% CI."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = (float(v) for v in wilson_ci(k1, n1))
    l2, u2 = (float(v) for v in wilson_ci(k2, n2))
    d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def odds_ratio_ci(a: float, b: float, c: float, d: float) -> tuple[float, float, float]:
    """Odds ratio (a*d)/(b*c) with Woolf 95% CI; adds 0.5 to every cell if any cell is 0."""
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    or_ = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return or_, float(np.exp(np.log(or_) - 1.96 * se)), float(np.exp(np.log(or_) + 1.96 * se))


def mantel_haenszel(tables: list[tuple[int, int, int, int]]) -> dict:
    """Mantel–Haenszel OR (RGB 95% CI) and CMH chi-square test over strata.

    Each table is (a, b, c, d) = (group yes, group no, reference yes, reference no).
    Strata with an empty side are skipped.
    """
    R = S = PR = PS_QR = QS = 0.0
    num = var = 0.0
    used = 0
    for a, b, c, d in tables:
        n = a + b + c + d
        if n < 2 or (a + b) == 0 or (c + d) == 0:
            continue
        used += 1
        r, s = a * d / n, b * c / n
        p, q = (a + d) / n, (b + c) / n
        R, S = R + r, S + s
        PR, PS_QR, QS = PR + p * r, PS_QR + p * s + q * r, QS + q * s
        num += a - (a + b) * (a + c) / n
        var += (a + b) * (c + d) * (a + c) * (b + d) / (n ** 2 * (n - 1))
    if used == 0 or R == 0 or S == 0 or var == 0:
        return {"mh_or": np.nan, "mh_or_low": np.nan, "mh_or_high": np.nan, "cmh_chi2": np.nan,
                "cmh_p": np.nan, "strata_used": used}
    mh = R / S
    se = np.sqrt(PR / (2 * R ** 2) + PS_QR / (2 * R * S) + QS / (2 * S ** 2))
    chi2 = num ** 2 / var
    return {"mh_or": mh, "mh_or_low": float(np.exp(np.log(mh) - 1.96 * se)),
            "mh_or_high": float(np.exp(np.log(mh) + 1.96 * se)), "cmh_chi2": chi2,
            "cmh_p": float(stats.chi2.sf(chi2, 1)), "strata_used": used}


def breslow_day(tables: list[tuple[int, int, int, int]], common_or: float) -> tuple[float, float]:
    """Breslow–Day test that the odds ratio is the same in every stratum (no Tarone correction).

    A small p-value means the effect differs between years, so a single pooled OR hides that.
    """
    stat, k = 0.0, 0
    for a, b, c, d in tables:
        n1, n0, m1 = a + b, c + d, a + c
        if n1 == 0 or n0 == 0 or m1 == 0 or m1 == n1 + n0:
            continue
        lo, hi = max(0, m1 - n0), min(n1, m1)
        qa, qb, qc = 1 - common_or, n0 - m1 + common_or * (n1 + m1), -common_or * n1 * m1
        if abs(qa) < 1e-12:
            roots = [-qc / qb]
        else:
            disc = np.sqrt(max(qb ** 2 - 4 * qa * qc, 0.0))
            roots = [(-qb + disc) / (2 * qa), (-qb - disc) / (2 * qa)]
        A = next((r for r in roots if lo - 1e-9 <= r <= hi + 1e-9), None)
        if A is None or A <= 0 or A >= n1 or A >= m1 or n0 - m1 + A <= 0:
            continue
        var = 1 / (1 / A + 1 / (n1 - A) + 1 / (m1 - A) + 1 / (n0 - m1 + A))
        stat += (a - A) ** 2 / var
        k += 1
    if k < 2:
        return np.nan, np.nan
    return stat, float(stats.chi2.sf(stat, k - 1))


def standardised_rd(df: pd.DataFrame, g: pd.Series, r: pd.Series, strata: str = "year") -> float:
    """Risk difference after giving both sides the whole file's year mix (direct standardisation, pp)."""
    w = df[strata].value_counts(normalize=True)
    diff = 0.0
    for s, ws in w.items():
        in_s = df[strata] == s
        gs, rs = df.loc[g & in_s, "y_bin"], df.loc[r & in_s, "y_bin"]
        if len(gs) == 0 or len(rs) == 0:
            return np.nan
        diff += ws * (gs.mean() - rs.mean())
    return 100 * diff


# --------------------------------------------------------------------------- contrasts
def analyze_contrast(df: pd.DataFrame, label: str, source: str, group: Mask, ref: Mask,
                  strata: str = "year") -> tuple[dict, list[dict]]:
    """All statistics for one binary contrast; also returns per-stratum odds ratios."""
    g, r = group(df).fillna(False).astype(bool), ref(df).fillna(False).astype(bool)
    if (g & r).any():
        raise ValueError(f"Group and reference overlap for '{label}'.")
    y = df["y_bin"]
    a, b = int(y[g].sum()), int((1 - y[g]).sum())
    c, d = int(y[r].sum()), int((1 - y[r]).sum())
    n1, n2 = a + b, c + d
    if n1 == 0 or n2 == 0:
        raise ValueError(f"Empty side in contrast '{label}'.")
    table = np.array([[a, b], [c, d]])
    expected = stats.contingency.expected_freq(table)
    if expected.min() < 5:
        test, p = "Fisher exact", float(stats.fisher_exact(table)[1])
    else:
        test, p = "chi-square", float(stats.chi2_contingency(table, correction=False)[1])
    rd, rd_lo, rd_hi = newcombe_rd_ci(a, n1, c, n2)
    or_, or_lo, or_hi = odds_ratio_ci(a, b, c, d)
    l1, h1 = wilson_ci(a, n1)

    strata_tables, by_year = [], []
    for s, part in df.groupby(strata):
        gs, rs = g.loc[part.index], r.loc[part.index]
        ys = part["y_bin"]
        t = (int(ys[gs].sum()), int((1 - ys[gs]).sum()), int(ys[rs].sum()), int((1 - ys[rs]).sum()))
        strata_tables.append(t)
        ok = t[0] + t[1] > 0 and t[2] + t[3] > 0
        o = odds_ratio_ci(*t) if ok else (np.nan, np.nan, np.nan)
        by_year.append({"contrast": label, strata: s, "n_group": t[0] + t[1], "n_reference": t[2] + t[3],
                        "group_rate_pct": 100 * t[0] / (t[0] + t[1]) if t[0] + t[1] else np.nan,
                        "reference_rate_pct": 100 * t[2] / (t[2] + t[3]) if t[2] + t[3] else np.nan,
                        "odds_ratio": o[0], "or_low": o[1], "or_high": o[2]})
    mh = mantel_haenszel(strata_tables)
    mh["breslow_day_p"] = breslow_day(strata_tables, mh["mh_or"])[1] if np.isfinite(mh["mh_or"]) else np.nan
    row = {
        "kind": "contrast", "relationship": label, "source": source, "test": test,
        "n_group": n1, "n_reference": n2,
        "group_rate_pct": 100 * a / n1, "group_ci_low": 100 * float(l1), "group_ci_high": 100 * float(h1),
        "reference_rate_pct": 100 * c / n2,
        "rd_pp": 100 * rd, "rd_low": 100 * rd_lo, "rd_high": 100 * rd_hi,
        "odds_ratio": or_, "or_low": or_lo, "or_high": or_hi, "p_raw": p,
        "rd_year_adj_pp": standardised_rd(df, g, r, strata), **mh,
        "p_year_adj": mh["cmh_p"],
    }
    return row, by_year


# --------------------------------------------------------------------------- numeric
def auc_with_ci(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """AUC (P(score of yes > no), ties 1/2) via Mann–Whitney, Hanley–McNeil 95% CI, and its p-value."""
    pos, neg = x[y == 1], x[y == 0]
    n1, n0 = len(pos), len(neg)
    u, p = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    auc = u / (n1 * n0)
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0))
    return float(auc), float(auc - 1.96 * se), float(auc + 1.96 * se), float(p)


def van_elteren(x: pd.Series, y: pd.Series, strata: pd.Series) -> tuple[float, float]:
    """Stratified Wilcoxon rank-sum test (van Elteren); returns (p-value, size-weighted within-stratum AUC)."""
    T = V = 0.0
    aucs, weights = [], []
    for _, idx in strata.groupby(strata).groups.items():
        xs, ys = x.loc[idx].to_numpy(dtype=float), y.loc[idx].to_numpy()
        n1, n = int(ys.sum()), len(ys)
        n0 = n - n1
        if n1 == 0 or n0 == 0:
            continue
        ranks = stats.rankdata(xs)
        W = ranks[ys == 1].sum()
        _, counts = np.unique(xs, return_counts=True)
        tie = (counts ** 3 - counts).sum() / (n * (n - 1)) if n > 1 else 0.0
        var = n1 * n0 / 12 * (n + 1 - tie)
        w = 1 / (n + 1)
        T += w * (W - n1 * (n + 1) / 2)
        V += w ** 2 * var
        aucs.append((W - n1 * (n1 + 1) / 2) / (n1 * n0))
        weights.append(n)
    if V == 0:
        return np.nan, np.nan
    z = T / np.sqrt(V)
    return float(2 * stats.norm.sf(abs(z))), float(np.average(aucs, weights=weights))


def analyze_numeric(df: pd.DataFrame, label: str, source: str, strata: str = "year") -> dict:
    col = label.split(" ")[0]
    x, y = df[col].astype(float), df["y_bin"]
    auc, lo, hi, p = auc_with_ci(x.to_numpy(), y.to_numpy())
    p_adj, auc_within = van_elteren(x, y, df[strata])
    return {
        "kind": "numeric", "relationship": label, "source": source, "test": "Mann–Whitney U",
        "n_group": int(y.sum()), "n_reference": int((1 - y).sum()),
        "median_yes": float(x[y == 1].median()), "median_no": float(x[y == 0].median()),
        "auc": auc, "auc_low": lo, "auc_high": hi, "rank_biserial": 2 * auc - 1, "p_raw": p,
        "auc_within_year": auc_within, "p_year_adj": p_adj,
    }


# --------------------------------------------------------------------------- multiple comparisons
def holm(p: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values (NaN kept)."""
    s = p.dropna().sort_values()
    m = len(s)
    adj = np.maximum.accumulate([(m - i) * v for i, v in enumerate(s.to_numpy())])
    return pd.Series(np.minimum(adj, 1.0), index=s.index).reindex(p.index)


def benjamini_hochberg(p: pd.Series) -> pd.Series:
    """Benjamini–Hochberg FDR adjusted p-values (NaN kept)."""
    s = p.dropna().sort_values()
    m = len(s)
    raw = s.to_numpy() * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(raw[::-1])[::-1]
    return pd.Series(np.minimum(adj, 1.0), index=s.index).reindex(p.index)


def classify(row: pd.Series, alpha: float = 0.05) -> str:
    """Plain-language verdict combining the adjusted p-value with practical relevance."""
    sig_raw = row["p_raw_holm"] < alpha
    sig_adj = row["p_year_adj_holm"] < alpha
    if row["kind"] == "contrast":
        relevant = (abs(row["rd_year_adj_pp"]) >= MIN_RD_PP
                    and not (OR_BAND[0] <= row["mh_or"] <= OR_BAND[1]))
    else:
        relevant = not (AUC_BAND[0] <= row["auc_within_year"] <= AUC_BAND[1])
    if "invalid" in row["relationship"]:
        return "row-level test not valid (period-level variable, see DA-08)"
    if sig_adj and relevant:
        return "holds after year adjustment"
    if sig_adj:
        return "significant but small after year adjustment"
    if sig_raw:
        return "only raw — explained by year mix"
    return "no evidence"


def run_tests(df: pd.DataFrame, strata: str = "year") -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, by_year = [], []
    for label, (source, g, r) in CONTRASTS.items():
        row, by = analyze_contrast(df, label, source, g, r, strata)
        rows.append(row)
        by_year.extend(by)
    for label, source in NUMERIC.items():
        rows.append(analyze_numeric(df, label, source, strata))
    out = pd.DataFrame(rows)
    for col in ("p_raw", "p_year_adj"):
        out[f"{col}_holm"] = holm(out[col])
        out[f"{col}_bh"] = benjamini_hochberg(out[col])
    out["breslow_day_p_bh"] = benjamini_hochberg(out["breslow_day_p"]) if "breslow_day_p" in out else np.nan
    out["effect_varies_by_year"] = out["breslow_day_p_bh"] < 0.05
    out["verdict"] = out.apply(classify, axis=1)
    return out, pd.DataFrame(by_year)


# --------------------------------------------------------------------------- plot
def plot_effects(results: pd.DataFrame, out_path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    c = results[results["kind"] == "contrast"].sort_values("mh_or").reset_index(drop=True)
    y = np.arange(len(c))
    fig, ax = plt.subplots(figsize=(10, 6.4), dpi=130)
    ax.axvspan(*OR_BAND, color="#f2f2f2", zorder=0, label=f"OR {OR_BAND[0]}–{OR_BAND[1]} (negligible)")
    ax.errorbar(c["odds_ratio"], y + 0.17, xerr=[c["odds_ratio"] - c["or_low"], c["or_high"] - c["odds_ratio"]],
                fmt="o", ms=4, color=COLOR_RAW, ecolor=COLOR_RAW, capsize=2, label="raw OR (95% CI)")
    ax.errorbar(c["mh_or"], y - 0.17, xerr=[c["mh_or"] - c["mh_or_low"], c["mh_or_high"] - c["mh_or"]],
                fmt="o", ms=4, color=COLOR_ADJ, ecolor=COLOR_ADJ, capsize=2,
                label="year-adjusted Mantel–Haenszel OR (95% CI)")
    ax.axvline(1, color=INK_2, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16], ["0.25", "0.5", "1", "2", "4", "8", "16"])
    ax.set_yticks(y, c["relationship"], fontsize=8)
    ax.tick_params(length=0, colors=INK_2, labelsize=8)
    ax.tick_params(axis="y", labelcolor=INK)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("odds ratio of subscribing, group vs reference (log scale)", color=INK_2, fontsize=8)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Most effects shrink after year adjustment; some disappear or reverse",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.925, "Year (2008/2009/2010) derived from row order. Associations only.",
             fontsize=8.5, color=INK_2)
    fig.subplots_adjust(left=0.32, right=0.97, bottom=0.1, top=0.88)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", default="data/raw/bank-additional-full.csv")
    p.add_argument("--fig", default="reports/figures/statistical_effects.png")
    p.add_argument("--tables-dir", default="reports/tables")
    args = p.parse_args(argv)

    df = add_helpers(load_data(args.data))
    results, by_year = run_tests(df)
    plot_effects(results, args.fig)
    t = Path(args.tables_dir)
    t.mkdir(parents=True, exist_ok=True)
    results.round(6).to_csv(t / "statistical_tests.csv", index=False)
    by_year.round(4).to_csv(t / "statistical_tests_by_year.csv", index=False)

    cols = ["relationship", "group_rate_pct", "reference_rate_pct", "rd_pp", "rd_year_adj_pp", "odds_ratio",
            "mh_or", "auc", "auc_within_year", "p_raw_holm", "p_year_adj_holm", "verdict"]
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 45):
        print(results[cols].round(4))
    return {"results": results, "by_year": by_year}


if __name__ == "__main__":
    main()
