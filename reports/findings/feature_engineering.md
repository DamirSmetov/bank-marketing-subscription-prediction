# Feature Engineering

All features use only information known **before** the call. `duration` is not used.

## Features in `src/features/engineering.py`

- `campaign_log`
- `age_60_plus`
- `previously_contacted`
- `has_any_loan`
- `month_sin`, `month_cos`: the month placed on a circle (`month_encoding: cyclic`)
- `use_macro: false` drops the five macroeconomic indicators, for the "with or without" comparison

## Validation check

Logistic regression with `class_weight="balanced"`, trained and validated on time windows inside
the first 80% of rows. The last 20% (the future test set) is not used.

ROC-AUC on validation:

| variant | train 0%-60% / val 60%-80% | train 0%-70% / val 70%-80% |
|---|---|---|
| baseline (month one-hot) | 0.485 | 0.659 |
| + new features | 0.483 | 0.662 |
| month cyclic | 0.467 | 0.469 |
| without macro features | 0.64 | 0.664 |

ROC-AUC and PR-AUC for every run are in `reports/tables/feature_engineering.csv`.

## Subscription rate over time

| period | rows | subscription_rate |
|---|---|---|
| 0%-60% | 24705 | 4.8% |
| 60%-80% | 8235 | 11.1% |
| 80%-100% | 8236 | 30.8% |

## Decisions

- **Month stays one-hot.** The rare months (March, September, October, December) have a very high
  subscription rate. One-hot with an `infrequent` bucket keeps that, sin/cos does not.
- **The new features are off by default** (`add: []`). They changed validation ROC-AUC by less than 0.005,
  but they stay available for experiments.
- **Macro indicators are risky when the period changes.** Trained on the first 60% of rows, the model with
  macro indicators can fall below ROC-AUC 0.5 on the next period, while the model without them holds up.
  The modeling part should compare `use_macro: true` and `use_macro: false`.
- The subscription rate grows a lot over time, so how the data is split matters.
