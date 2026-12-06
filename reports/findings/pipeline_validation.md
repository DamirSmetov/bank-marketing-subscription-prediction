# Pipeline Validation

Data: `bank-additional-full.csv` after removing duplicates (41176 rows).
Pipeline is fitted on the first 70% of rows and checked on rows 70%–80%.
The last 20% (future test set) is not used.

**Result: 8 / 8 checks passed.**

| Check | Status | Details |
|---|---|---|
| No leakage columns | ✅ PASS | duration and y are not in the output |
| Output schema | ✅ PASS | 61 numeric columns, no NaN/inf |
| Pipeline ignores y | ✅ PASS | fit(X) and fit(X, y) give the same result |
| Row independence | ✅ PASS | row-by-row, batch and shuffled transforms are identical |
| Reproducibility | ✅ PASS | two independent runs give identical output |
| Save / load | ✅ PASS | joblib save/load gives identical output |
| Shuffled-label test | ✅ PASS | mean ROC-AUC with shuffled labels = 0.514 over 10 runs (min 0.387, max 0.656); real labels: 0.659 |
| Config variants | ✅ PASS | onehot + standard (default): 61; ordinal + no scaling (trees): 20; unknown -> mode: 52; unknown -> nan: 61; all new features + cyclic month: 58; without macro: 56; PCA 95%: 23; robust scaler: 61 |

Run again with `python -m src.preprocessing.validate`.
