"""The full preprocessing pipeline.

Run: python -m src.preprocessing.pipeline
Writes reports/tables/feature_names.csv and models/preprocessor.joblib (not in git).

Usage in model code:
    pre = build_preprocessor()
    X_train_t = pre.fit_transform(X_train)   # fit on train only
    X_test_t = pre.transform(X_test)

    model = Pipeline([("pre", build_preprocessor()), ("clf", LogisticRegression())])

Remove duplicates (cleaning.drop_duplicates) and split off y (split_xy) first.
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from src.config import PROJECT_ROOT, load_config
from src.data.load import load_raw, split_xy
from src.features.engineering import FeatureEngineer
from src.features.pca import make_pca
from src.preprocessing.cleaning import build_cleaning_steps, drop_duplicates
from src.preprocessing.outliers import build_outlier_step

SCALERS = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "minmax": MinMaxScaler,
}

# Columns created inside the pipeline that are already 0/1 and are not scaled.
BINARY_FLAGS = ["contacted_before"]


def make_encoder(method: str = "onehot", min_frequency: float | None = 0.001):
    """Category encoder. Categories never seen in training do not break it."""
    if method == "onehot":
        return OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=min_frequency,
            drop="if_binary",
            sparse_output=False,
        )
    if method == "ordinal":
        return OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            min_frequency=min_frequency,
        )
    raise ValueError(f"Unknown encoding method: {method}")


def make_scaler(method: str = "standard"):
    if method == "none":
        return "passthrough"
    if method not in SCALERS:
        raise ValueError(f"Unknown scaling method: {method}")
    return SCALERS[method]()


def feature_lists(data_cfg: dict | None = None) -> tuple[list[str], list[str]]:
    """Numerical and categorical model features, without leakage columns."""
    data_cfg = data_cfg or load_config()
    leakage = set(data_cfg["leakage_columns"])
    numerical = [c for c in data_cfg["numerical"] if c not in leakage]
    categorical = [c for c in data_cfg["categorical"] if c not in leakage]
    return numerical, categorical


def build_column_transformer(numerical, categorical, flags=None, encoding="onehot",
                             min_frequency=0.001, scaling="standard") -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", make_scaler(scaling), numerical),
            ("cat", make_encoder(encoding, min_frequency), categorical),
            ("flags", "passthrough", flags if flags is not None else BINARY_FLAGS),
        ],
        remainder="drop",  # drops duration and anything else not listed
        verbose_feature_names_out=False,
    )


def build_preprocessor(cfg: dict | None = None, data_cfg: dict | None = None) -> Pipeline:
    """Build the pipeline: unknown, pdays, outliers, extra features, encoding and scaling, optional PCA.

    Fit it on the training set only. The output is a pandas DataFrame with readable column names.
    """
    cfg = cfg or load_config("preprocessing.yaml")
    numerical, categorical = feature_lists(data_cfg)

    feat_cfg = cfg.get("features") or {}
    if not feat_cfg.get("use_macro", True):
        macro = set((data_cfg or load_config())["macro_columns"])
        numerical = [c for c in numerical if c not in macro]
    engineer = FeatureEngineer(add=feat_cfg.get("add") or [],
                               month_encoding=feat_cfg.get("month_encoding", "onehot"))
    numerical = numerical + engineer.new_numeric()
    flags = BINARY_FLAGS + engineer.new_flags()
    if engineer.month_encoding == "cyclic":
        categorical = [c for c in categorical if c != "month"]

    columns = build_column_transformer(
        numerical,
        categorical,
        flags=flags,
        encoding=cfg["encoding"]["method"],
        min_frequency=cfg["encoding"]["min_frequency"],
        scaling=cfg["scaling"]["method"],
    )
    steps = [
        *build_cleaning_steps(cfg),
        build_outlier_step(cfg),
        ("features", engineer),
        ("columns", columns),
    ]
    pca_cfg = cfg.get("pca") or {}
    if pca_cfg.get("enabled", False):
        steps.append(("pca", make_pca(pca_cfg.get("n_components", 0.95))))
    pipe = Pipeline(steps)
    return pipe.set_output(transform="pandas")


def main() -> pd.DataFrame:
    df, _ = drop_duplicates(load_raw())
    X, y = split_xy(df)

    # Example split by time (80/20). The real split is done in the modeling part.
    n_train = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:n_train], X.iloc[n_train:]

    pre = build_preprocessor()
    X_train_t = pre.fit_transform(X_train)
    X_test_t = pre.transform(X_test)

    assert list(X_train_t.columns) == list(X_test_t.columns)
    assert not X_train_t.isna().any().any() and not X_test_t.isna().any().any()
    assert "duration" not in X_train_t.columns

    names = pd.DataFrame({"feature": X_train_t.columns})
    out_table = PROJECT_ROOT / "reports" / "tables" / "feature_names.csv"
    out_table.parent.mkdir(parents=True, exist_ok=True)
    names.to_csv(out_table, index=False)

    out_model = PROJECT_ROOT / "models" / "preprocessor.joblib"
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pre, out_model)

    print(f"Train: {X_train.shape} -> {X_train_t.shape}")
    print(f"Test:  {X_test.shape} -> {X_test_t.shape}")
    print(f"Features: {X_train_t.shape[1]} (saved to {out_table})")
    print(f"Preprocessor saved to {out_model}")
    return X_train_t


if __name__ == "__main__":
    main()
