from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, load_config


class SchemaError(ValueError):
    """The file does not match the expected columns or types."""


def load_raw(path: str | Path | None = None, validate: bool = True) -> pd.DataFrame:
    """Load bank-additional-full.csv as is.

    Row order is kept because the file is sorted by call date
    (May 2008 to November 2010).
    """
    cfg = load_config()
    path = Path(path) if path else PROJECT_ROOT / cfg["raw_path"]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download bank-additional.zip from UCI "
            "and put bank-additional-full.csv into data/raw/."
        )

    df = pd.read_csv(path, sep=cfg["separator"])
    if validate:
        validate_schema(df, cfg)
    return df


def validate_schema(df: pd.DataFrame, cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    expected = set(cfg["numerical"]) | set(cfg["categorical"]) | {cfg["target"]}

    missing = expected - set(df.columns)
    extra = set(df.columns) - expected
    if missing or extra:
        raise SchemaError(f"Column mismatch. Missing: {sorted(missing)}, unexpected: {sorted(extra)}")

    non_numeric = [c for c in cfg["numerical"] if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise SchemaError(f"Expected numeric columns: {non_numeric}")

    labels = set(df[cfg["target"]].unique())
    if not labels <= {"yes", "no"}:
        raise SchemaError(f"Unexpected target values: {labels}")


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split features from the target and encode the target as 0/1."""
    cfg = load_config()
    y = (df[cfg["target"]] == cfg["positive_label"]).astype(int).rename("y")
    X = df.drop(columns=[cfg["target"]])
    return X, y


if __name__ == "__main__":
    data = load_raw()
    X, y = split_xy(data)
    print(f"Loaded {data.shape[0]} rows, {data.shape[1]} columns")
    print(f"Subscription rate (y=1): {y.mean():.2%}")
