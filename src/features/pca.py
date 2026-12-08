"""PCA analysis and the optional PCA step of the pipeline.

Run: python -m src.features.pca
Writes reports/findings/pca_analysis.md, reports/figures/pca_explained_variance.png,
reports/tables/pca_explained_variance.csv and reports/tables/pca_loadings.csv

PCA is fitted on train only and runs after encoding and scaling, so it only makes
sense with one-hot encoding and a scaler. Tree models do not need it.
The last 20% of rows are not used here.
"""
import copy
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from src.config import PROJECT_ROOT, load_config  # noqa: E402
from src.data.load import load_raw, split_xy  # noqa: E402
from src.preprocessing.cleaning import drop_duplicates  # noqa: E402

THRESHOLDS = [0.80, 0.90, 0.95, 0.99]
TRAIN_END, VAL_END = 0.7, 0.8


def make_pca(n_components=0.95) -> PCA:
    if isinstance(n_components, float) and not 0 < n_components < 1:
        raise ValueError("The share of variance must be between 0 and 1")
    return PCA(n_components=n_components, svd_solver="full", random_state=42)


def components_for(explained_ratio: np.ndarray, thresholds=THRESHOLDS) -> dict:
    """Number of components needed to reach each share of variance."""
    cumulative = np.cumsum(explained_ratio)
    return {t: int(np.searchsorted(cumulative, t - 1e-12) + 1) for t in thresholds}


def top_loadings(pca: PCA, feature_names, n_components=3, top=5) -> pd.DataFrame:
    """Features with the largest absolute weight in the first components."""
    rows = []
    for i in range(min(n_components, pca.n_components_)):
        weights = pd.Series(pca.components_[i], index=feature_names)
        for feature, w in weights.reindex(weights.abs().sort_values(ascending=False).index)[:top].items():
            rows.append({"component": f"PC{i + 1}", "feature": feature, "loading": round(float(w), 3)})
    return pd.DataFrame(rows)


def _md(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> dict:
    # Imported here to avoid a circular import with pipeline.py
    from src.preprocessing.pipeline import build_preprocessor

    warnings.filterwarnings("ignore", message="Found unknown categories")
    cfg = load_config("preprocessing.yaml")
    cfg["pca"] = {"enabled": False}

    df, _ = drop_duplicates(load_raw())
    X, y = split_xy(df)
    n = len(X)
    X_tr, y_tr = X.iloc[: int(TRAIN_END * n)], y.iloc[: int(TRAIN_END * n)]
    X_va, y_va = X.iloc[int(TRAIN_END * n): int(VAL_END * n)], y.iloc[int(TRAIN_END * n): int(VAL_END * n)]

    pre = build_preprocessor(cfg)
    Z_tr = pre.fit_transform(X_tr)
    full = PCA(svd_solver="full").fit(Z_tr)
    ratio = full.explained_variance_ratio_
    needed = components_for(ratio)

    results = []
    for label, pca_cfg in [("without PCA", {"enabled": False}),
                           *[(f"PCA {int(t * 100)}%", {"enabled": True, "n_components": t})
                             for t in (0.90, 0.95)]]:
        c = copy.deepcopy(cfg)
        c["pca"] = pca_cfg
        model = Pipeline([("pre", build_preprocessor(c)),
                          ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_va)[:, 1]
        n_feat = model.named_steps["pre"].transform(X_va.iloc[:1]).shape[1]
        results.append({"variant": label, "n_features": n_feat,
                        "roc_auc": round(roc_auc_score(y_va, proba), 3),
                        "pr_auc": round(average_precision_score(y_va, proba), 3)})
    results = pd.DataFrame(results)

    out = PROJECT_ROOT / "reports"
    for sub in ("findings", "figures", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    variance = pd.DataFrame({"component": np.arange(1, len(ratio) + 1),
                             "explained_ratio": ratio.round(4),
                             "cumulative": np.cumsum(ratio).round(4)})
    variance.to_csv(out / "tables" / "pca_explained_variance.csv", index=False)
    loadings = top_loadings(full, Z_tr.columns)
    loadings.to_csv(out / "tables" / "pca_loadings.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(variance["component"], variance["cumulative"], marker=".", color="#2a6f97")
    for t in (0.90, 0.95):
        ax.axhline(t, linestyle="--", linewidth=1, color="grey")
        ax.axvline(needed[t], linestyle=":", linewidth=1, color="grey")
        ax.annotate(f"{int(t * 100)}%: {needed[t]} comp.", (needed[t], t),
                    textcoords="offset points", xytext=(-110, 5), fontsize=9)
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title(f"PCA on {Z_tr.shape[1]} preprocessed features (train 0-70%)")
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(out / "figures" / "pca_explained_variance.png", dpi=150)
    plt.close(fig)

    needed_df = pd.DataFrame({"explained variance": [f"{int(t * 100)}%" for t in needed],
                              "components": list(needed.values())})
    report = f"""# PCA Analysis

PCA is fitted on the train part only: the first 70% of rows after preprocessing
(one-hot encoding and StandardScaler, {Z_tr.shape[1]} features). The last 20% of the data is not used.

![Explained variance](../figures/pca_explained_variance.png)

## Components needed

{_md(needed_df)}

## Largest weights in the first components

{_md(loadings)}

## Model check (logistic regression, train 0-70%, validation 70-80%)

{_md(results)}

## Decision

- PCA can be switched on as the last pipeline step with `pca.enabled: true` in `configs/preprocessing.yaml`.
- It is **off by default**. It does not improve the validation scores, and it makes the features hard to
  explain: SHAP or feature importance would describe components instead of real client attributes.
- PCA only makes sense for linear models and KNN with one-hot encoding and scaling, not for tree models.
"""
    (out / "findings" / "pca_analysis.md").write_text(report, encoding="utf-8")

    print(needed_df.to_string(index=False))
    print(results.to_string(index=False))
    print(f"Saved: {out / 'findings' / 'pca_analysis.md'}")
    return {"needed": needed, "results": results}


if __name__ == "__main__":
    main()