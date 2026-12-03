"""DA-02: Target class distribution for the Bank Marketing dataset.

Computes positive/negative counts and proportions for the target `y`,
saves a bar chart and a JSON summary that `reports/findings/target_imbalance.md`
quotes from.

Usage (from repo root):
    python -m src.analysis.target_distribution \
        --data data/raw/bank-additional-full.csv
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

TARGET_COL = "y"
POSITIVE_LABEL = "yes"
NEGATIVE_LABEL = "no"

# Chart colors: positive class emphasised, negative class recessive gray.
COLOR_POSITIVE = "#257de0"
COLOR_NEGATIVE = "#b3b3b3"
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"


@dataclass(frozen=True)
class TargetDistribution:
    n_total: int
    n_positive: int
    n_negative: int
    pct_positive: float  # 0-100
    pct_negative: float  # 0-100
    imbalance_ratio: float  # negatives per positive
    majority_baseline_accuracy: float  # 0-1, accuracy of always predicting "no"

    def to_dict(self) -> dict:
        return asdict(self)


def load_data(path: str | Path, sep: str | None = None) -> pd.DataFrame:
    """Read the CSV. UCI files use ';' — auto-detect if `sep` is None."""
    path = Path(path)
    if sep is None:
        with path.open("r", encoding="utf-8") as fh:
            header = fh.readline()
        sep = ";" if header.count(";") > header.count(",") else ","
    df = pd.read_csv(path, sep=sep)
    df.columns = [c.strip().strip('"') for c in df.columns]
    return df


def compute_target_distribution(
    df: pd.DataFrame,
    target: str = TARGET_COL,
    positive: str = POSITIVE_LABEL,
    negative: str = NEGATIVE_LABEL,
) -> TargetDistribution:
    """Return counts/percentages of the binary target.

    Raises ValueError if the column is missing, has nulls, or contains
    labels other than `positive`/`negative` (so a silent encoding change
    upstream cannot skew the numbers).
    """
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in data.")
    y = df[target]
    if y.isna().any():
        raise ValueError(f"Target column '{target}' contains {int(y.isna().sum())} missing values.")
    y = y.astype(str).str.strip().str.lower()
    unexpected = set(y.unique()) - {positive, negative}
    if unexpected:
        raise ValueError(f"Unexpected target labels: {sorted(unexpected)}")
    if len(y) == 0:
        raise ValueError("Empty dataframe.")

    n_pos = int((y == positive).sum())
    n_neg = int((y == negative).sum())
    n = n_pos + n_neg
    return TargetDistribution(
        n_total=n,
        n_positive=n_pos,
        n_negative=n_neg,
        pct_positive=round(100 * n_pos / n, 2),
        pct_negative=round(100 * n_neg / n, 2),
        imbalance_ratio=round(n_neg / n_pos, 2) if n_pos else float("inf"),
        majority_baseline_accuracy=round(max(n_pos, n_neg) / n, 4),
    )


def plot_target_distribution(dist: TargetDistribution, out_path: str | Path) -> Path:
    """Horizontal bar chart of class counts with count + % labels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    labels = ["No (did not subscribe)", "Yes (subscribed)"]
    counts = [dist.n_negative, dist.n_positive]
    pcts = [dist.pct_negative, dist.pct_positive]
    colors = [COLOR_NEGATIVE, COLOR_POSITIVE]

    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    bars = ax.barh(labels, counts, color=colors, height=0.55, edgecolor="white", linewidth=2)
    for bar, c, p in zip(bars, counts, pcts):
        ax.text(
            bar.get_width() + max(counts) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{c:,}  ({p:.1f}%)",
            va="center", ha="left", fontsize=10, color=INK_PRIMARY,
        )

    ax.set_xlim(0, max(counts) * 1.22)
    ax.set_xlabel("Number of contacts (rows)", color=INK_SECONDARY, fontsize=9)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
    ax.tick_params(axis="y", labelcolor=INK_PRIMARY, labelsize=10)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")

    fig.suptitle("Target distribution: term-deposit subscription (y)",
                 x=0.02, ha="left", fontsize=12, fontweight="bold", color=INK_PRIMARY)
    fig.text(
        0.02, 0.86,
        f"n = {dist.n_total:,} contacts  |  {dist.imbalance_ratio:.1f} 'no' for every 'yes'  |  "
        f"always-'no' baseline accuracy = {dist.majority_baseline_accuracy:.1%}",
        ha="left", fontsize=9, color=INK_SECONDARY,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> TargetDistribution:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", default="data/raw/bank-additional-full.csv")
    p.add_argument("--sep", default=None, help="CSV separator (auto-detected if omitted)")
    p.add_argument("--target", default=TARGET_COL)
    p.add_argument("--fig", default="reports/figures/target_distribution.png")
    p.add_argument("--summary", default="reports/findings/target_distribution.json")
    args = p.parse_args(argv)

    df = load_data(args.data, sep=args.sep)
    dist = compute_target_distribution(df, target=args.target)
    plot_target_distribution(dist, args.fig)

    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(json.dumps(dist.to_dict(), indent=2) + "\n", encoding="utf-8")

    print(pd.DataFrame(
        {"count": [dist.n_negative, dist.n_positive],
         "percent": [dist.pct_negative, dist.pct_positive]},
        index=[NEGATIVE_LABEL, POSITIVE_LABEL],
    ).to_string())
    print(f"Imbalance ratio (no:yes) = {dist.imbalance_ratio}:1")
    print(f"Saved figure -> {args.fig}\nSaved summary -> {args.summary}")
    return dist


if __name__ == "__main__":
    main()
