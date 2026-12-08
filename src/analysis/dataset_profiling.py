"""DA-01: reproducible profiling of the Bank Marketing dataset.

Usage (from the repository root):

    python -m src.analysis.dataset_profiling \
        --input data/raw/bank-additional-full.csv \
        --tables-dir reports/tables \
        --findings-dir reports/findings

Outputs:
    reports/tables/dataset_profile.csv     one row per column
    reports/findings/dataset_profile.md    dataset-level summary + data-quality notes

The raw CSV is never modified and must not be committed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "y"
UNKNOWN_TOKEN = "unknown"
# Columns where a sentinel value encodes "not applicable" rather than a real number.
SENTINELS = {"pdays": 999}
# Known leakage column for the pre-call prediction task (see project agreement).
LEAKAGE_COLUMNS = {"duration"}
MACRO_COLUMNS = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]

PROFILE_COLUMNS = [
    "column", "dtype", "kind", "n_rows", "n_missing", "pct_missing",
    "n_unknown", "pct_unknown", "n_unique", "min", "max", "mean", "median",
    "std", "top_value", "top_value_pct", "sentinel_value", "n_sentinel",
    "pct_sentinel", "flags",
]


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the UCI csv; the separator is detected (UCI uses ';')."""
    return pd.read_csv(path, sep=None, engine="python")


def _kind(s: pd.Series) -> str:
    return "numeric" if pd.api.types.is_numeric_dtype(s) else "categorical"


def profile_column(df: pd.DataFrame, col: str) -> dict:
    s = df[col]
    n = len(s)
    kind = _kind(s)
    n_missing = int(s.isna().sum())
    n_unknown = int((s.astype(str).str.strip().str.lower() == UNKNOWN_TOKEN).sum()) if kind == "categorical" else 0
    n_unique = int(s.nunique(dropna=True))
    vc = s.value_counts(dropna=True)

    row = {
        "column": col, "dtype": str(s.dtype), "kind": kind, "n_rows": n,
        "n_missing": n_missing, "pct_missing": round(100 * n_missing / n, 3),
        "n_unknown": n_unknown, "pct_unknown": round(100 * n_unknown / n, 3),
        "n_unique": n_unique,
        "min": np.nan, "max": np.nan, "mean": np.nan, "median": np.nan, "std": np.nan,
        "top_value": vc.index[0] if len(vc) else np.nan,
        "top_value_pct": round(100 * vc.iloc[0] / n, 3) if len(vc) else np.nan,
        "sentinel_value": np.nan, "n_sentinel": 0, "pct_sentinel": 0.0,
    }
    if kind == "numeric":
        row.update(min=s.min(), max=s.max(), mean=round(float(s.mean()), 4),
                   median=float(s.median()), std=round(float(s.std()), 4))
    if col in SENTINELS:
        k = int((s == SENTINELS[col]).sum())
        row.update(sentinel_value=SENTINELS[col], n_sentinel=k, pct_sentinel=round(100 * k / n, 3))

    flags = []
    if n_unique <= 1:
        flags.append("constant")
    if n_missing:
        flags.append("has_nulls")
    if n_unknown:
        flags.append("has_unknown")
    if row["n_sentinel"]:
        flags.append(f"sentinel_{SENTINELS[col]}")
    if col in LEAKAGE_COLUMNS:
        flags.append("leakage_for_pre_call_model")
    if col in MACRO_COLUMNS:
        flags.append("macro_context")
    if col == TARGET:
        flags.append("target")
    if kind == "numeric" and n_unique > 1:
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        if iqr > 0 and n_out / n > 0.01:
            flags.append(f"outliers_iqr_{100 * n_out / n:.1f}pct")
    row["flags"] = ";".join(flags)
    return row


def build_profile(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([profile_column(df, c) for c in df.columns], columns=PROFILE_COLUMNS)


def dataset_summary(df: pd.DataFrame) -> dict:
    n_dup = int(df.duplicated().sum())
    out = {
        "n_rows": len(df), "n_cols": df.shape[1],
        "n_numeric": int(sum(_kind(df[c]) == "numeric" for c in df)),
        "n_categorical": int(sum(_kind(df[c]) == "categorical" for c in df)),
        "n_duplicates": n_dup,
        "n_missing_total": int(df.isna().sum().sum()),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 2),
    }
    if TARGET in df:
        vc = df[TARGET].value_counts()
        out["target_counts"] = vc.to_dict()
        pos = df[TARGET].astype(str).str.lower().eq("yes").mean()
        out["target_pos_rate"] = round(100 * float(pos), 2)
    return out


def _md_table(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in frame.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines)


def render_findings(df: pd.DataFrame, profile: pd.DataFrame, source: str) -> str:
    """Markdown report; every number is computed, nothing is hard-coded."""
    s = dataset_summary(df)
    p = profile.set_index("column")
    out = ["# DA-01 — Dataset Profile (Bank Marketing)", "",
           f"_Auto-generated by `src/analysis/dataset_profiling.py` from `{source}`. "
           "Re-run the script to refresh._", "", "## 1. Overview", "",
           f"- Rows: **{s['n_rows']:,}**; columns: **{s['n_cols']}** "
           f"({s['n_numeric']} numeric, {s['n_categorical']} categorical)",
           f"- True nulls (NaN): **{s['n_missing_total']}**",
           f"- Fully duplicated rows: **{s['n_duplicates']}**",
           f"- In-memory size: {s['memory_mb']} MB"]
    if "target_counts" in s:
        out.append(f"- Target `{TARGET}`: {s['target_counts']} — positive rate **{s['target_pos_rate']}%**")
    out += ["", "## 2. Column summary", "",
            _md_table(profile[["column", "dtype", "n_unique", "pct_missing", "pct_unknown", "min", "max", "flags"]]), ""]

    out += ["## 3. Missing / `unknown` values", "",
            "The dataset has no NaN values in the usual sense; missingness is encoded as the string "
            f"`{UNKNOWN_TOKEN}` in categorical columns."]
    unk = profile[profile["n_unknown"] > 0].sort_values("pct_unknown", ascending=False)
    if len(unk):
        out += ["", _md_table(unk[["column", "n_unknown", "pct_unknown"]]), ""]
    else:
        out += ["", "No `unknown` values found.", ""]

    out += ["## 4. Data-quality observations", ""]
    obs = []
    if s["n_missing_total"] == 0:
        obs.append("No NaN values: missing information must be handled via `unknown` categories.")
    if s["n_duplicates"]:
        obs.append(f"{s['n_duplicates']} fully duplicated rows — decision (keep/drop) removed before the model split by the DE pipeline (DE-03, Aisana); "
                   "duplicates may be legitimate repeated contacts with near-identical profiles.")
    for c, v in SENTINELS.items():
        if c in p.index and p.loc[c, "n_sentinel"]:
            obs.append(f"`{c}` uses sentinel `{v}` ({p.loc[c, 'pct_sentinel']}% of rows) meaning 'not previously contacted' (see also the `poutcome` check below); "
                       "it is not a real number of days and must be treated as a category/flag, not as a numeric value.")
    if "default" in p.index and p.loc["default", "pct_unknown"] > 0:
        obs.append(f"`default` has {p.loc['default', 'pct_unknown']}% `unknown`; check how many `yes` exist — "
                   "very low variance may make it uninformative.")
    for c in LEAKAGE_COLUMNS:
        if c in p.index:
            obs.append(f"`{c}` is only known after the call → **excluded from the main pre-call model** "
                       "(leakage); may be studied separately in EDA.")
    if "default" in df:
        n_yes = int((df["default"] == "yes").sum())
        obs.append(f"`default`: only {n_yes} rows with `yes` → almost no signal beyond the `unknown` vs `no` split.")
    if "duration" in df and TARGET in df:
        z = df["duration"] == 0
        obs.append(f"`duration == 0` in {int(z.sum())} rows (positive rate there: "
                   f"{100 * df.loc[z, TARGET].eq('yes').mean() if z.any() else 0:.1f}%).")
    if {"pdays", "poutcome"} <= set(df.columns):
        sent = df["pdays"] == 999
        n_fail = int((sent & (df["poutcome"] == "failure")).sum())
        n_ne = int((~sent & (df["poutcome"] == "nonexistent")).sum())
        obs.append(f"`pdays` vs `poutcome`: {n_fail} rows have `pdays==999` but `poutcome=='failure'` "
                   f"(previously contacted, days since contact not recorded); {n_ne} rows have a real `pdays` "
                   "with `poutcome=='nonexistent'`. So `pdays==999` is not identical to 'never contacted' — use `poutcome`/`previous` together.")
    const = profile[profile["n_unique"] <= 1]["column"].tolist()
    obs.append(f"Constant columns: {const}" if const else "No constant columns.")
    macro = [c for c in MACRO_COLUMNS if c in p.index]
    if macro:
        lows = {c: int(p.loc[c, "n_unique"]) for c in macro}
        obs.append(f"Macro indicators {lows} have very few unique values: they are monthly/quarterly snapshots "
                   "shared by many clients, so rows are not independent in time and they are strongly correlated with each other "
                   "(multicollinearity risk; to be quantified in DA-06).")
    out_cols = profile[profile["flags"].str.contains("outliers_iqr", na=False)]
    for _, r in out_cols.iterrows():
        out_cols_flag = [f for f in r["flags"].split(";") if f.startswith("outliers_iqr")][0]
        obs.append(f"`{r['column']}`: heavy tail ({out_cols_flag.replace('outliers_iqr_', '')} outside 1.5·IQR; max={r['max']}).")
    for c in ("age", "campaign", "previous"):
        if c in p.index:
            obs.append(f"`{c}` range: [{p.loc[c, 'min']}, {p.loc[c, 'max']}], median {p.loc[c, 'median']}.")
    out += [f"- {o}" for o in obs]
    out += ["", "## 5. Reproduce", "",
            "```bash", "python -m src.analysis.dataset_profiling --input data/raw/bank-additional-full.csv", "pytest tests/test_dataset_profiling.py", "```", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/raw/bank-additional-full.csv")
    ap.add_argument("--tables-dir", default="reports/tables")
    ap.add_argument("--findings-dir", default="reports/findings")
    a = ap.parse_args(argv)

    df = load_data(a.input)
    profile = build_profile(df)
    Path(a.tables_dir).mkdir(parents=True, exist_ok=True)
    Path(a.findings_dir).mkdir(parents=True, exist_ok=True)
    profile.to_csv(Path(a.tables_dir) / "dataset_profile.csv", index=False)
    (Path(a.findings_dir) / "dataset_profile.md").write_text(render_findings(df, profile, a.input), encoding="utf-8")
    print(f"Profiled {df.shape[0]} rows x {df.shape[1]} cols -> {a.tables_dir}, {a.findings_dir}")


if __name__ == "__main__":
    main()
