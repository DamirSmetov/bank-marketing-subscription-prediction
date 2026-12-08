# Data Quality Report

Dataset: `bank-additional-full.csv`, 41188 rows and 21 columns. Positive class (`y = yes`): 11.27%.

## 1. Missing values

Empty cells (NaN): **0**. Missing information is stored as the category `unknown` and as `pdays = 999` instead.

### `unknown` in categorical columns

| column | n_unknown | pct_unknown |
|---|---|---|
| default | 8597 | 20.87 |
| education | 1731 | 4.2 |
| housing | 990 | 2.4 |
| loan | 990 | 2.4 |
| job | 330 | 0.8 |
| marital | 80 | 0.19 |

## 2. `pdays = 999`, `previous`, `poutcome`

- `pdays = 999` (not contacted in a previous campaign): **39673** rows (96.32%).
- Rows with `pdays = 999` but `previous > 0`: **4110**. So 999 is a flag, not a number of days.
- `poutcome = nonexistent`: 35563 rows. Matches `previous = 0` exactly: **True**.

## 3. Duplicates

- Full duplicate rows: **12**.
- Same features with a different target: **0**.
- Each duplicate pair sits next to its copy in time. There is no client ID, so a pair may also be two different clients with the same attributes.

## 4. Value ranges

| column | min | max | allowed | n_out_of_range |
|---|---|---|---|---|
| age | 17 | 98 | [17, 100] | 0 |
| duration | 0 | 4918 | [0, inf] | 0 |
| campaign | 1 | 56 | [1, inf] | 0 |
| pdays | 0 | 999 | [0, 999] | 0 |
| previous | 0 | 7 | [0, inf] | 0 |

## 5. Rare categories (under 0.1% of rows)

| column | value | count |
|---|---|---|
| education | illiterate | 18 |
| default | yes | 3 |

## 6. Outliers (1.5 * IQR rule, for information only)

| column | n_outliers | pct_outliers |
|---|---|---|
| age | 469 | 1.14 |
| duration | 2963 | 7.19 |
| campaign | 2406 | 5.84 |
| pdays | 82 | 0.2 |
| previous | 5625 | 13.66 |
| emp.var.rate | 0 | 0.0 |
| cons.price.idx | 0 | 0.0 |
| cons.conf.idx | 447 | 1.09 |
| euribor3m | 0 | 0.0 |
| nr.employed | 0 | 0.0 |

`pdays` is checked without the 999 flag. The macroeconomic columns have one value per month, so their IQR outliers are not errors.

## 7. Decisions for the preprocessing pipeline

| Issue | Decision | Task |
|---|---|---|
| `unknown` in categorical columns | keep it as its own category, it carries signal | #10 |
| `pdays = 999` | add the flag `contacted_before` and replace 999 so it is not read as a number | #10 |
| `default = yes` (3 rows) | merge into a rare-category bucket | #13 |
| Full duplicates | remove before the train/test split | #11 |
| Outliers in `campaign` and `age` | review and cap with thresholds fitted on train only | #12 |
| `duration` | leave out of the main model, it is known only after the call | #15 |
