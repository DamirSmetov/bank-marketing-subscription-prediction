"""Reproducible stratified random splitting for UCI Bank Marketing."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.analysis.time_utils import derive_period
from src.config import PROJECT_ROOT, load_config
from src.data.load import load_raw, split_xy
from src.preprocessing.cleaning import drop_duplicates


IndexArray = NDArray[np.intp]
CVFold = tuple[IndexArray, IndexArray]


@dataclass(frozen=True)
class DatasetPartition:
    """Features, labels, and period metadata indexed by original row ID."""

    X: pd.DataFrame
    y: pd.Series
    period: pd.Series


@dataclass(frozen=True)
class ModelingSplit:
    """Train, validation, test, and positional CV indices within train."""

    train: DatasetPartition
    validation: DatasetPartition
    test: DatasetPartition
    cv_folds: tuple[CVFold, ...]


def load_modeling_split() -> ModelingSplit:
    """Load the configured dataset and split it with label stratification."""
    data_cfg = load_config("data.yaml")
    preprocessing_cfg = load_config("preprocessing.yaml")
    cfg = load_config("modeling.yaml")["split"]
    raw_path = PROJECT_ROOT / data_cfg["raw_path"]

    if sha256(raw_path.read_bytes()).hexdigest() != cfg["raw_sha256"].lower():
        raise ValueError(f"CSV SHA-256 does not match configs/modeling.yaml: {raw_path}")

    raw = load_raw(raw_path)
    if raw.empty:
        raise ValueError("The original CSV file is empty.")
    period = derive_period(raw, start_year=cfg["start_year"])

    if preprocessing_cfg["drop_duplicates"]:
        raw, _ = drop_duplicates(raw)

    X, y = split_xy(raw)
    blocked = set(data_cfg["leakage_columns"]) | {"duration"}
    X = X.drop(columns=X.columns.intersection(blocked))

    seed = cfg["random_state"]
    development_ids, test_ids = train_test_split(
        X.index.to_numpy(),
        test_size=cfg["test_size"],
        stratify=y.to_numpy(),
        random_state=seed,
    )
    train_ids, validation_ids = train_test_split(
        development_ids,
        test_size=cfg["validation_size"],
        stratify=y.loc[development_ids].to_numpy(),
        random_state=seed,
    )

    def partition(row_ids: IndexArray) -> DatasetPartition:
        """Restore source row order for stable score tie-breaking."""
        index = np.sort(row_ids)
        labels = y.loc[index]
        if set(labels.unique()) != {0, 1}:
            raise ValueError("Every modeling partition must contain both classes.")
        return DatasetPartition(X.loc[index], labels, period.loc[index])

    train = partition(train_ids)
    validation = partition(validation_ids)
    test = partition(test_ids)
    if train.y.value_counts().min() < cfg["cv_folds"]:
        raise ValueError("Each class in train must have at least one row per CV fold.")

    cv = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    return ModelingSplit(train, validation, test, tuple(cv.split(train.X, train.y)))


def main() -> None:
    """Show partition sizes and class proportions."""
    split = load_modeling_split()
    for name, part in (
        ("Train", split.train),
        ("Validation", split.validation),
        ("Test", split.test),
    ):
        print(f"{name}: {len(part.y):,} rows, {part.y.mean():.2%} positive")
    print(f"Stratified CV folds within train: {len(split.cv_folds)}")


if __name__ == "__main__":
    main()
