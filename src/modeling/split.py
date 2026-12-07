"""Chronological splitting of the original UCI Bank Marketing CSV."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.analysis.time_utils import derive_period
from src.config import PROJECT_ROOT, load_config
from src.data.load import load_raw, split_xy
from src.preprocessing.cleaning import drop_duplicates


IndexArray = NDArray[np.intp]
CVFold = tuple[IndexArray, IndexArray]


@dataclass(frozen=True)
class DatasetPartition:
    """Features, labels, and periods indexed by original CSV row positions."""

    X: pd.DataFrame
    y: pd.Series
    period: pd.Series


@dataclass(frozen=True)
class ModelingSplit:
    """Three chronological windows and positional CV indices within train."""

    train: DatasetPartition
    validation: DatasetPartition
    test: DatasetPartition
    cv_folds: tuple[CVFold, ...]


def _require_both_classes(y: pd.Series, window: str) -> None:
    """Checks that both classes are present in the window."""
    if set(y.unique()) != {0, 1}:
        raise ValueError(f"{window}: expected both classes, 0 and 1.")


def _make_partition(
    X: pd.DataFrame,
    y: pd.Series,
    period: pd.Series,
    mask: pd.Series,
    name: str,
) -> DatasetPartition:
    """Selects a window and validates row alignment and ordering."""
    partition = DatasetPartition(
        X=X.loc[mask].copy(),
        y=y.loc[mask].copy(),
        period=period.loc[mask].copy(),
    )

    index = partition.X.index
    if index.empty:
        raise ValueError(f"{name}: empty partition.")
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError(f"{name}: original row order has been violated.")
    if not index.equals(partition.y.index) or not index.equals(partition.period.index):
        raise ValueError(f"{name}: X, y, and period indices do not match.")
    if not partition.period.is_monotonic_increasing:
        raise ValueError(f"{name}: monthly periods are not in chronological order.")

    _require_both_classes(partition.y, name)
    return partition


def _build_cv_folds(
    train: DatasetPartition,
    validation_starts: list[str],
) -> tuple[CVFold, ...]:
    """Creates expanding-window cross-validation folds."""
    starts = pd.PeriodIndex(validation_starts, freq="M")
    if len(starts) < 2 or not starts.is_unique or not starts.is_monotonic_increasing:
        raise ValueError("At least two strictly increasing, unique CV boundaries are required.")

    if not starts.isin(train.period).all():
        raise ValueError("Each CV window must start at a month present in train.")

    ends = [*starts[1:], train.period.iloc[-1] + 1]
    folds: list[CVFold] = []

    for number, (start, end) in enumerate(zip(starts, ends), start=1):
        train_idx = np.flatnonzero(train.period.lt(start).to_numpy())
        val_mask = train.period.ge(start) & train.period.lt(end)
        val_idx = np.flatnonzero(val_mask.to_numpy())

        if train_idx.size == 0 or val_idx.size == 0:
            raise ValueError(f"Fold {number}: empty train or validation window.")
        if train_idx[-1] >= val_idx[0]:
            raise ValueError(f"Fold {number}: train overlaps with validation.")
        if train.period.iloc[train_idx[-1]] >= train.period.iloc[val_idx[0]]:
            raise ValueError(f"Fold {number}: boundary splits a monthly block.")

        _require_both_classes(train.y.iloc[train_idx], f"Fold {number}, train")
        _require_both_classes(train.y.iloc[val_idx], f"Fold {number}, validation")
        folds.append((train_idx, val_idx))

    return tuple(folds)


def load_modeling_split() -> ModelingSplit:
    """Loads the validated CSV and splits it using monthly boundaries."""
    data_cfg = load_config("data.yaml")
    preprocessing_cfg = load_config("preprocessing.yaml")
    split_cfg = load_config("modeling.yaml")["split"]

    raw_path = PROJECT_ROOT / data_cfg["raw_path"]
    actual_sha256 = sha256(raw_path.read_bytes()).hexdigest()
    if actual_sha256 != split_cfg["raw_sha256"].lower():
        raise ValueError(
            f"SHA-256 hash of {raw_path} does not match configs/modeling.yaml. "
            "Check the CSV version and ensure the original row order has been preserved."
        )

    raw = load_raw(raw_path)
    if raw.empty:
        raise ValueError("The original CSV file is empty.")

    period = pd.Series(
        pd.PeriodIndex(
            derive_period(raw, start_year=split_cfg["start_year"]),
            freq="M",
        ),
        index=raw.index,
        name="period",
    )

    if preprocessing_cfg["drop_duplicates"]:
        raw, _ = drop_duplicates(raw)
        period = period.loc[raw.index]

    X, y = split_xy(raw)
    blocked = set(data_cfg["leakage_columns"]) | {"duration"}
    X = X.drop(columns=X.columns.intersection(blocked))
    if set(X.columns) & (blocked | {data_cfg["target"]}):
        raise ValueError("Forbidden columns were included in the feature matrix.")

    train_end = pd.Period(split_cfg["train_end"], freq="M")
    validation_end = pd.Period(split_cfg["validation_end"], freq="M")
    if train_end >= validation_end:
        raise ValueError("train_end must precede validation_end.")
    if not period.isin([train_end]).any() or not period.isin([validation_end]).any():
        raise ValueError("Both boundaries must correspond to months present in the dataset.")

    train = _make_partition(X, y, period, period.le(train_end), "Train")
    validation = _make_partition(
        X,
        y,
        period,
        period.gt(train_end) & period.le(validation_end),
        "Validation",
    )
    test = _make_partition(X, y, period, period.gt(validation_end), "Test")

    if not (
        train.X.index[-1] < validation.X.index[0]
        and validation.X.index[-1] < test.X.index[0]
    ):
        raise ValueError("Original row order violated: train → validation → test.")

    if not (
        train.period.iloc[-1] < validation.period.iloc[0]
        and validation.period.iloc[-1] < test.period.iloc[0]
    ):
        raise ValueError("Train, validation, and test monthly periods overlap.")

    if len(train.X) + len(validation.X) + len(test.X) != len(X):
        raise ValueError("The split must cover all rows after cleaning.")

    cv_folds = _build_cv_folds(train, split_cfg["cv_validation_starts"])
    return ModelingSplit(train, validation, test, cv_folds)


def main() -> None:
    """Displays partition sizes and boundaries for manual inspection."""
    split = load_modeling_split()

    for name, partition in (
        ("Train", split.train),
        ("Validation", split.validation),
        ("Test", split.test),
    ):
        first = partition.period.iloc[0]
        last = partition.period.iloc[-1]
        print(f"{name}: {len(partition.X):,} rows, {first} → {last}")

    for number, (train_idx, val_idx) in enumerate(split.cv_folds, start=1):
        first = split.train.period.iloc[val_idx[0]]
        last = split.train.period.iloc[val_idx[-1]]
        print(
            f"CV {number}: train={len(train_idx):,}, "
            f"validation={len(val_idx):,}, {first} → {last}"
        )


if __name__ == "__main__":
    main()