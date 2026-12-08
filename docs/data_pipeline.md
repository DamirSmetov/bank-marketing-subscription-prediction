
Owner: Aisana Orazkulova (`OAisana`). This document describes how raw data becomes model-ready features.

## 2. How to use

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.load import load_raw, split_xy
from src.preprocessing.cleaning import drop_duplicates
from src.preprocessing.pipeline import build_preprocessor

df, _ = drop_duplicates(load_raw())
X, y = split_xy(df)
# ... chronological split into X_train / X_test ...

model = Pipeline([("pre", build_preprocessor()), ("clf", LogisticRegression(max_iter=2000))])
model.fit(X_train, y_train)          
proba = model.predict_proba(X_test)[:, 1]
```

Settings come from `configs/preprocessing.yaml`. To try another setting in code without editing the file:

```python
from src.config import load_config
cfg = load_config("preprocessing.yaml")
cfg["encoding"]["method"] = "ordinal"     
cfg["scaling"]["method"] = "none"
cfg["features"]["use_macro"] = False      
pre = build_preprocessor(cfg)
```

## 3. Configuration (`configs/preprocessing.yaml`)

| Key | Default | Options | Task |
|---|---|---|---|
| `drop_duplicates` | `true` | true / false | #11 |
| `unknown_strategy` | `keep` | keep / mode / nan | #10 |
| `unknown_per_column` | `{}` | per-column override | #10 |
| `pdays_fill_value` | `-1` | any number | #10 |
| `outliers.method` | `quantile` | quantile / iqr | #12 |
| `outliers.columns` | `campaign: [null, 0.99]` | column → [lower, upper] | #12 |
| `encoding.method` | `onehot` | onehot / ordinal | #13 |
| `encoding.min_frequency` | `0.001` | share of train rows | #13 |
| `scaling.method` | `standard` | standard / robust / minmax / none | #14 |
| `features.month_encoding` | `onehot` | onehot / cyclic | #15 |
| `features.add` | `[]` | campaign_log, age_60_plus, previously_contacted, has_any_loan | #15 |
| `features.use_macro` | `true` | true / false | #15 |
| `pca.enabled` | `false` | true / false | #16 |
| `pca.n_components` | `0.95` | share of variance or integer | #16 |

Recommended settings:

| Model | encoding | scaling | pca |
|---|---|---|---|
| Logistic Regression, KNN | onehot | standard | optional |
| Decision Tree, Random Forest, Gradient Boosting | ordinal | none | off |

## 4. Key decisions

| Issue | Decision | Why |
|---|---|---|
| `duration` | never used as a model feature | known only after the call (leakage) |
| `unknown` (up to 21% in `default`) | kept as its own category | dropping rows loses data; "not reported" can be a signal |
| `pdays = 999` (96% of rows) | flag + replace value | 999 is "not contacted", not a number of days |
| 12 duplicates | removed before the split | a copy in train and in test would inflate scores |
| `campaign` outliers | capped at the 99th percentile of train | long tail, ~1.6% subscription above the threshold |
| `age` | not capped | clients 60+ grow from 0.4% to 9.3% of calls later and subscribe often |
| rare categories | merged into `infrequent` | `default = yes` has only 3 rows |
| `month` | one-hot | rare months (mar, sep, oct, dec) have ~45–50% subscription |
| new features, PCA | available, off by default | did not improve validation scores |

## 5. Leakage protection

- Every step that learns something (mode for `unknown`, outlier thresholds, scaler statistics, category list,
  PCA) learns it in `fit()`, which is called on train only.
- Duplicates are removed before the split.
- `duration` and `y` are dropped by the `ColumnTransformer` (`remainder="drop"`).
- Feature and PCA decisions were checked on validation windows inside the first 80% of rows;
  the last 20% (future test set) was not used.
- `python -m src.preprocessing.validate` checks this automatically (see section 7).

## 6. Findings for the ML part

- **Time shift.** The subscription rate grows from 4.8% (first 60% of rows) to 11.1% (60–80%) and 30.8% (last 20%).
- **Macro indicators are risky under time shift.** With train = first 60%, logistic regression with macro
  features gets ROC-AUC 0.485 on the next period, without them 0.640 (`reports/findings/feature_engineering.md`).
  Compare `use_macro: true / false`.
- **Months.** In a chronological 80/20 split there is no September in train and only 10 December rows;
  unseen categories go to the `infrequent` column (a warning `Found unknown categories` is expected).
- **PC1 = economy.** The five macro indicators are strongly correlated (`reports/findings/pca_analysis.md`).

## 7. Scripts and reports

| Command | Output |
|---|---|
| `python -m src.data.load` | prints shape and target rate |
| `python -m src.data.quality` | `reports/findings/data_quality.md`, `reports/tables/data_quality.csv` |
| `python -m src.preprocessing.cleaning` | `data/interim/bank_clean.csv` (not in git) |
| `python -m src.preprocessing.outliers` | `reports/findings/outlier_treatment.md`, `reports/tables/outlier_bounds.csv` |
| `python -m src.preprocessing.pipeline` | `reports/tables/feature_names.csv`, `models/preprocessor.joblib` (not in git) |
| `python -m src.features.evaluate` | `reports/findings/feature_engineering.md`, `reports/tables/feature_engineering.csv` |
| `python -m src.features.pca` | `reports/findings/pca_analysis.md`, `reports/figures/pca_explained_variance.png` |
| `python -m src.preprocessing.validate` | `reports/findings/pipeline_validation.md` (exit code 1 if a check fails) |
| `pytest -q` | unit tests on synthetic data (no CSV needed) |

## 8. Reproducibility

- Python 3.10+, packages in `requirements.txt`.
- No randomness in preprocessing; PCA uses `svd_solver="full"` and `random_state=42`.
- Validation confirms that two independent runs and a joblib save/load give identical output.
