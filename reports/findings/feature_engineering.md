# Feature Engineering

All features use only information known **before** the call. `duration` is excluded (leakage).

## Implemented features (`src/features/engineering.py`)

- `campaign_log`
- `age_60_plus`
- `previously_contacted`
- `has_any_loan`
- `month_sin`, `month_cos` — cyclic month encoding (option `month_encoding: cyclic`)
- `use_macro: false` — drops the 5 macroeconomic indicators (for the ML experiment "with vs without")

## Validation check

Logistic regression (`class_weight="balanced"`), chronological windows inside the first 80% of the data.
The last 20% (future test set) is **not used** here.

ROC-AUC on validation:

| variant | train 0%-60% / val 60%-80% | train 0%-70% / val 70%-80% |
|---|---|---|
| baseline (month one-hot) | 0.485 | 0.659 |
| + new features | 0.483 | 0.662 |
| month cyclic | 0.467 | 0.469 |
| without macro features | 0.64 | 0.664 |

Full results (ROC-AUC and PR-AUC): `reports/tables/feature_engineering.csv`.

## Target rate changes over time

| period | rows | subscription_rate |
|---|---|---|
| 0%-60% | 24705 | 4.8% |
| 60%-80% | 8235 | 11.1% |
| 80%-100% | 8236 | 30.8% |

## Decisions

- **Month stays one-hot** (default). Rare months (March, September, October, December) have a very high
  subscription rate; one-hot with an `infrequent` bucket keeps this, cyclic sin/cos does not.
- **New features are off by default** (`add: []`): they changed validation ROC-AUC by less than 0.005.
  They stay available for ML experiments and for interpretation.
- **Macro features are a risk under time shift.** When train covers only the first period, the model with
  macro indicators can fall below ROC-AUC 0.5 on the next period, while the model without them stays stable.
  The ML part should compare both variants (`use_macro: true / false`).
- The subscription rate grows strongly over time, so the chronological split matters a lot.
