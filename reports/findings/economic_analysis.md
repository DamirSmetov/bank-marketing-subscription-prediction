# DA-06 — Economic Indicators and Correlations

**Sprint:** 2 · **Workstream:** DA · **Task:** DA-06 (issue #12)
**Dataset:** UCI Bank Marketing, `bank-additional-full.csv` (41,188 rows)
**Reproduce:** `python -m src.analysis.economic_analysis --data data/raw/bank-additional-full.csv` (≈ 10 s; add `--skip-models` to skip §5)
**Outputs:** `reports/figures/economic_correlations.png`, `reports/figures/economic_over_time.png`, `reports/tables/economic_correlations.csv`, `reports/tables/economic_periods.csv`, `reports/tables/economic_feature_groups.csv`
**Tests:** `pytest tests/test_economic_analysis.py tests/test_time_utils.py`

> **Short answer.** The five macro indicators are (1) almost the same variable measured five ways, (2) fully determined by the calendar month of the call, and (3) correlated with `y` mostly because conversion rose over time while rates fell. They help a model on a **random** split but add almost nothing on a **time-ordered** split. → Test them as a **separate feature group** and always report both validation schemes.

The indicators: `emp.var.rate` (quarterly), `cons.price.idx` (monthly), `cons.conf.idx` (monthly), `euribor3m` (daily), `nr.employed` (quarterly). Year is derived from row order (`src/analysis/time_utils.py`; a new year starts when the month sequence goes backwards — reproduces the DA-02 split at rows 27,690 / 39,130).

---

## 1. Correlations between the indicators

![Economic correlations](../figures/economic_correlations.png)

**Pearson r (all rows)** — full matrix in `reports/tables/economic_correlations.csv`:

| | emp.var.rate | cons.price.idx | cons.conf.idx | euribor3m | nr.employed |
|---|---:|---:|---:|---:|---:|
| emp.var.rate | 1 | | | | |
| cons.price.idx | 0.78 | 1 | | | |
| cons.conf.idx | 0.20 | 0.06 | 1 | | |
| euribor3m | **0.97** | 0.69 | 0.28 | 1 | |
| nr.employed | **0.91** | 0.52 | 0.10 | **0.95** | 1 |

Spearman (rank) gives the same picture (`emp.var.rate`–`euribor3m` 0.94, `emp.var.rate`–`nr.employed` 0.95, `euribor3m`–`nr.employed` 0.93).

**Variance inflation factors (all five together):**

| Feature | VIF |
|---|---:|
| euribor3m | **63.9** |
| emp.var.rate | **32.9** |
| nr.employed | **30.7** |
| cons.price.idx | 6.3 |
| cons.conf.idx | 2.6 |

VIF > 10 is the usual warning line. Keeping **one** of the trio `euribor3m` / `emp.var.rate` / `nr.employed` brings everything down to a safe level, e.g.:
- {`euribor3m`, `cons.price.idx`, `cons.conf.idx`} → VIF 2.1 / 2.0 / 1.1
- {`nr.employed`, `cons.price.idx`, `cons.conf.idx`} → VIF 1.4 / 1.4 / 1.0

---

## 2. Correlations with the target

| Feature | Pearson r with `y` (all rows) | Spearman | Direction |
|---|---:|---:|---|
| nr.employed | −0.355 | −0.284 | fewer employed → more `yes` |
| euribor3m | −0.308 | −0.267 | lower rate → more `yes` |
| emp.var.rate | −0.298 | −0.247 | lower → more `yes` |
| cons.price.idx | −0.136 | −0.122 | lower → more `yes` |
| cons.conf.idx | +0.055 | +0.041 | weak |

For comparison, the plain **row order** (time) has r = +0.293 with `y` — almost as strong as the best indicator, and it correlates −0.85 with `euribor3m`.

---

## 3. Temporal confounding

![Economic indicators over time](../figures/economic_over_time.png)

**3.1 The indicators are a calendar.** The file has only **26 distinct macro "snapshots"** (one per derived year-month; `euribor3m` varies daily but stays within the month). The share of each indicator's variance explained by the year-month (η²) is **1.00** for four indicators and **0.9996** for `euribor3m`. In other words, knowing the month and year of the call tells you the indicator values exactly. Per-month values are in `reports/tables/economic_periods.csv`.

**3.2 Everything moved together.**

| Derived year | Calls | Share of data | `yes` rate | Median `euribor3m` |
|---|---:|---:|---:|---:|
| 2008 | 27,690 | 67.2% | 4.8% | 4.96 |
| 2009 | 11,440 | 27.8% | 19.5% | 1.29 |
| 2010 | 2,058 | 5.0% | 52.1% | 0.85 |

Between 2008 and 2010 interest rates and employment fell (financial crisis), the bank made far fewer calls, and the conversion rate rose about 10×. Many other things also changed at the same time — mainly *who* was called (more `cellular`, more previously-contacted clients, see DA-05) and probably the campaign strategy itself. The data cannot separate these explanations.

**3.3 Inside a year, most of the link disappears.** Correlation with `y` computed separately inside each year (weighted by year size):

| Feature | All rows | 2008 | 2009 | 2010 | Within-year (weighted) |
|---|---:|---:|---:|---:|---:|
| nr.employed | −0.355 | +0.031 | −0.265 | +0.073 | **−0.049** |
| euribor3m | −0.308 | +0.002 | −0.209 | −0.051 | **−0.059** |
| emp.var.rate | −0.298 | −0.014 | −0.290 | −0.068 | **−0.093** |
| cons.price.idx | −0.136 | −0.021 | −0.184 | −0.065 | **−0.068** |
| cons.conf.idx | +0.055 | −0.036 | +0.257 | +0.058 | **+0.050** |

In 2008 (67% of the data) the correlation is essentially **zero**; the sign even flips for `nr.employed` in 2008 and 2010. Only 2009 keeps a clear link — and 2009 itself contains a strong trend (rates kept falling from 1.64 to 0.71 while the `yes` rate went from ~9% in May to ~50% in December). So the overall correlation of ≈ −0.3 is mainly a **between-period** effect.

**Interpretation (non-causal):** the indicators are a good *marker of the period* in which a call was made. We should not read them as "low interest rates make clients subscribe".

---

## 4. Related small-sample warnings

- Several months have very few calls: 2008-12 (10 calls), 2008-10 (67), 2010-11 (128). Their `yes` rates (e.g. 62.7% in 2008-10) are unstable.
- No calls in Jan/Feb of any year, and none in 2008-09. Indicator values for those periods never appear in training.
- Because all clients called in the same month share the same indicator values, rows are **not independent** with respect to these features: there are effectively 26 observations of the macro environment, not 41,188.

---

## 5. Should the indicators be tested as a separate feature group? — Yes

Quick exploratory check (not the final model): logistic regression, `class_weight="balanced"`, one-hot categoricals, scaled numerics, `duration` excluded. "Base" = pre-call client/campaign features (`age`, `campaign`, `previous`, `pdays_recorded` flag (`pdays != 999`), `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `day_of_week`, `poutcome`).

| Feature set | Random stratified 5-fold: PR-AUC | ROC-AUC | Time hold-out (last 20% rows): PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|
| base (no macro) | 0.400 ± 0.022 | 0.761 | 0.498 | 0.703 |
| macro only | 0.335 ± 0.010 | 0.750 | 0.248 | **0.339** |
| base + macro | **0.448** ± 0.018 | **0.792** | 0.509 | 0.703 |

Random-split positive rate = 11.3% (PR-AUC baseline 0.113). Time hold-out = rows 32,950+ (from May 2009 on), positive rate 30.8% (PR-AUC baseline 0.308); trained on earlier rows with 6.4% positives.

What this shows:
1. On a **random** split, macro adds +0.048 PR-AUC and +0.031 ROC-AUC — it looks useful.
2. On a **time** split, it adds only +0.011 PR-AUC and nothing in ROC-AUC.
3. **Macro alone fails out of time:** ROC-AUC 0.34 is *worse than random* — the relationship learned on 2008–early 2009 does not carry over to later periods.
4. The random-split gain is therefore mostly the model recognising the **period**, which is not something we can rely on for future campaigns.

---

## 6. Recommendations

| # | Recommendation |
|---|---|
| E1 | Treat the 5 indicators as one **separate feature group** ("macro"). Train and report every main model **with and without** it. |
| E2 | Always report both a **random stratified** and a **time-ordered** validation (DA-02 R7). Judge the macro group mainly by the time-ordered result. |
| E3 | If macro is kept, use **one** of `euribor3m` / `emp.var.rate` / `nr.employed` (+ optionally `cons.price.idx`, `cons.conf.idx`) in linear models — VIF drops from 64 to ≈ 2. Tree models are less sensitive, but importance will be split across the trio. |
| E4 | Do not interpret macro coefficients/importances as causal effects or as "the economy drives subscriptions". |
| E5 | `month` is also a period marker (DA-05). Consider testing `month` together with the macro group in the same ablation. |
| E6 | In production, use the latest **published** indicator values (they are released with a lag; DA-03). |

---

## 7. Limitations

- Year is reconstructed from row order; if the file is ever shuffled, `derive_year` will be wrong (the function relies on date order).
- The model check in §5 uses one simple model and one hold-out cut; numbers will move with other models/cut points, but the random-vs-time gap is the point.
- Includes the 12 exact duplicate rows (cleaning decision with Aisana); they do not change any figure here at the shown precision.
- The raw CSV is not committed (`data/raw/` is in `.gitignore`).
