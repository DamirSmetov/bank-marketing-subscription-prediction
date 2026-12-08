# Data Pipeline

Author: Aisana Orazkulova ([@OAisana](https://github.com/OAisana)), data engineering part of the project.

This page explains how the raw CSV turns into the features our models are trained on, which choices we made along the way and why.

## How it fits together

```
data/raw/bank-additional-full.csv              41,188 rows, 21 columns
  |
  |  load_raw()          check columns and types, keep the row order (it is the time order)
  |  drop_duplicates()   remove 12 exact duplicates, before any split
  |  split_xy()          separate the target y (yes = 1, no = 0)
  v
X: 41,176 rows, 20 columns
  |
  |  train / validation / test split, done in src/modeling/split.py
  v
build_preprocessor()     one sklearn Pipeline, fitted on the training set only
  1. UnknownHandler      keep "unknown" as its own category (or replace it, if configured)
  2. PdaysTransformer    pdays = 999 becomes the flag contacted_before, the value becomes -1
  3. OutlierCapper       cap campaign at the 99th percentile of train
  4. FeatureEngineer     extra features, off by default
  5. ColumnTransformer   scale numbers, one-hot encode categories, drop duration
  6. PCA                 off by default
  v
61 numeric features
```

## How to use it

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.load import load_raw, split_xy
from src.preprocessing.cleaning import drop_duplicates
from src.preprocessing.pipeline import build_preprocessor

df, _ = drop_duplicates(load_raw())
X, y = split_xy(df)
# split into X_train, X_test, y_train, y_test here

model = Pipeline([("pre", build_preprocessor()), ("clf", LogisticRegression(max_iter=2000))])
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
```

Because the preprocessing sits inside the model pipeline, it is fitted together with the model and only ever sees training data.

Settings are read from `configs/preprocessing.yaml`. You can also change them in code:

```python
from src.config import load_config

cfg = load_config("preprocessing.yaml")
cfg["encoding"]["method"] = "ordinal"
cfg["scaling"]["method"] = "none"
cfg["features"]["use_macro"] = False
pre = build_preprocessor(cfg)
```

## Settings

| Key | Default | Options |
|---|---|---|
| `drop_duplicates` | `true` | true, false |
| `unknown_strategy` | `keep` | keep, mode, nan |
| `unknown_per_column` | `{}` | a different strategy for single columns |
| `pdays_fill_value` | `-1` | any number |
| `outliers.method` | `quantile` | quantile, iqr |
| `outliers.columns` | `campaign: [null, 0.99]` | column: [lower, upper] |
| `encoding.method` | `onehot` | onehot, ordinal |
| `encoding.min_frequency` | `0.001` | share of training rows |
| `scaling.method` | `standard` | standard, robust, minmax, none |
| `features.month_encoding` | `onehot` | onehot, cyclic |
| `features.add` | `[]` | campaign_log, age_60_plus, previously_contacted, has_any_loan |
| `features.use_macro` | `true` | true, false |
| `pca.enabled` | `false` | true, false |
| `pca.n_components` | `0.95` | share of variance or a number of components |

For Logistic Regression and KNN, keep one-hot encoding and a scaler. Tree models work fine with `ordinal` encoding and `none` for scaling, which gives 20 columns instead of 61.

## Decisions and why we made them

| Issue | What we do | Why |
|---|---|---|
| `duration` | never used as a feature | it is only known after the call has ended |
| `unknown` (21% of `default`, 4% of `education`) | keep it as its own category | dropping those rows would lose a fifth of the data, and clients with unknown credit status subscribe less often, so it carries signal |
| `pdays = 999` (96% of rows) | turn it into a 0/1 flag and set the value to -1 | 999 means "not contacted before", not 999 days; 4,110 of these rows even have `previous > 0` |
| 12 duplicate rows | remove them before splitting | otherwise one copy can land in train and the other in test |
| long tail in `campaign` (up to 56 calls) | cap at 16, the 99th percentile of train | above 16 calls only 1.6% of clients subscribe, so the extra values add nothing |
| old clients | `age` is not capped | clients over 60 are 0.4% of early calls and 9.3% of later ones, and 41% to 47% of them subscribe |
| rare categories (`default = yes` has 3 rows) | merged into one `infrequent` column | three examples are not enough to learn from |
| `month` | one-hot | March, September, October and December have subscription rates of 44% to 51%; sin/cos encoding loses that |
| extra features and PCA | built, but off by default | neither improved the validation scores |

## Protection against leakage

- Every step that learns from data (the most frequent value, the outlier limits, scaler statistics, the list of categories, PCA) learns it in `fit()`, and `fit()` only sees the training set.
- Duplicates are removed before the split.
- `duration` and `y` are dropped by the `ColumnTransformer` (`remainder="drop"`).
- The feature and PCA comparisons used validation windows inside the first 80% of rows. The last 20% was never used to make choices.
- `python -m src.preprocessing.validate` runs eight automatic checks, listed below.

| Check | What it shows |
|---|---|
| No leakage columns | `duration` and `y` are not in the output |
| Output schema | train and test have the same numeric columns, with no NaN |
| Pipeline ignores y | fitting with or without y gives the same result |
| Row independence | a row is transformed the same way alone, in a batch or after shuffling |
| Reproducibility | two separate runs give the same output |
| Save / load | the pipeline gives the same output after saving and loading with joblib |
| Shuffled-label test | a model trained on shuffled labels scores ROC-AUC 0.514 on average, which is chance level (real labels give 0.659) |
| Config variants | eight different settings all build and run |

## What we passed on to the modeling part

- The subscription rate rises over time: 4.8% in the first 60% of rows, 11.1% in the next 20% and 30.8% in the last 20%.
- The macroeconomic columns are risky when the period changes. Trained on the first 60% of rows, logistic regression with these columns scores ROC-AUC 0.485 on the next period. Without them it scores 0.640. See `reports/findings/feature_engineering.md`.
- If the data is split by time, September never appears in the first 80% of rows and December has only 10 rows there. Unseen months go into the `infrequent` column, so the warning `Found unknown categories` is expected.
- The first PCA component is basically the economy: the five macroeconomic columns move together. See `reports/findings/pca_analysis.md`.

## Scripts and reports

| Command | Output |
|---|---|
| `python -m src.data.load` | prints the number of rows and the subscription rate |
| `python -m src.data.quality` | `reports/findings/data_quality.md`, `reports/tables/data_quality.csv` |
| `python -m src.preprocessing.cleaning` | `data/interim/bank_clean.csv` (not in git) |
| `python -m src.preprocessing.outliers` | `reports/findings/outlier_treatment.md`, `reports/tables/outlier_bounds.csv` |
| `python -m src.preprocessing.pipeline` | `reports/tables/feature_names.csv`, `models/preprocessor.joblib` (not in git) |
| `python -m src.features.evaluate` | `reports/findings/feature_engineering.md`, `reports/tables/feature_engineering.csv` |
| `python -m src.features.pca` | `reports/findings/pca_analysis.md`, `reports/figures/pca_explained_variance.png` |
| `python -m src.preprocessing.validate` | `reports/findings/pipeline_validation.md` (exits with code 1 if a check fails) |
| `pytest -q` | unit tests on small synthetic data, no CSV needed |

## Reproducibility

Install the packages from `requirements.txt` (Python 3.10 or newer). Preprocessing has no randomness, and PCA uses `svd_solver="full"` with `random_state=42`. The validation script confirms that repeated runs and a saved and reloaded pipeline give the same output.