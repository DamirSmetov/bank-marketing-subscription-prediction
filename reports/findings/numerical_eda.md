# DA-04 — Numerical Feature Distributions

**Sprint:** 2 · **Workstream:** DA · **Task:** DA-04 (issue #10)
**Dataset:** UCI Bank Marketing, `bank-additional-full.csv` (41,188 rows; 10 numerical predictors)
**Reproduce:** `python -m src.analysis.numerical_eda --data data/raw/bank-additional-full.csv`
**Outputs:** `reports/figures/numerical_distributions/*.png` (one per feature + `overview.png` + `target_separation.png`), `reports/tables/numerical_summary.csv`
**Tests:** `pytest tests/test_numerical_eda.py`

> All statements below are **descriptive associations** in this file (May 2008 – Nov 2010). A difference between `yes` and `no` does not mean the feature *causes* subscription.

---

## 1. How to read the numbers

- **Range / quartiles / skew / kurtosis** — computed on all rows, except `pdays` where the sentinel `999` is removed first (see §3.4).
- **IQR outliers** — values outside `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`. This is a flag for "far from the bulk", not a judgement that the value is wrong.
- **Target-wise difference** — median for `no` vs `yes`, plus the **single-feature AUC**: the probability that a random `yes` row has a higher value than a random `no` row (Mann–Whitney U / (n_yes·n_no)).
  0.5 = no separation; > 0.5 = higher values among `yes`; < 0.5 = lower values among `yes`. Distance from 0.5 shows strength in either direction.
- Base `yes` rate is **11.27%** (DA-02).

![Overview](../figures/numerical_distributions/overview.png)

---

## 2. Summary table

| Feature | Group | Min | Median | Max | Skew | IQR outliers | Median no / yes | AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `age` | client | 17 | 38 | 98 | 0.79 | 1.1% | 38 / 37 | 0.49 |
| `duration` ⚠️ | **leakage** | 0 | 180 | 4,918 | 3.26 | 7.2% | 163.5 / 449 | **0.82** |
| `campaign` | campaign | 1 | 2 | 56 | 4.76 | 5.8% | 2 / 2 | 0.44 |
| `pdays` (999 removed) | campaign | 0 | 6 | 27 | 1.46 | 5.4% | 6 / 6 | 0.49 |
| `previous` | campaign | 0 | 0 | 7 | 3.83 | 13.7%* | 0 / 0 | 0.61 |
| `emp.var.rate` | macro | −3.4 | 1.1 | 1.4 | −0.72 | 0% | 1.1 / −1.8 | **0.28** |
| `cons.price.idx` | macro | 92.20 | 93.75 | 94.77 | −0.23 | 0% | 93.92 / 93.20 | 0.39 |
| `cons.conf.idx` | macro | −50.8 | −41.8 | −26.9 | 0.30 | 1.1% | −41.8 / −40.4 | 0.54 |
| `euribor3m` | macro | 0.634 | 4.857 | 5.045 | −0.71 | 0% | 4.857 / 1.266 | **0.26** |
| `nr.employed` | macro | 4,963.6 | 5,191 | 5,228.1 | −1.04 | 0% | 5,195.8 / 5,099.1 | **0.25** |

\* For `previous`, Q1 = Q3 = 0, so every non-zero value counts as an "outlier". The 13.7% is really "share of clients contacted before", not noise.
Full statistics (mean, std, quartiles, fences, Mann–Whitney p) are in `reports/tables/numerical_summary.csv`.

![Target separation](../figures/numerical_distributions/target_separation.png)

**Ranking (pre-call features only, by distance of AUC from 0.5):** `nr.employed` ≈ `euribor3m` > `emp.var.rate` > `cons.price.idx` > `previous` > `campaign` > `cons.conf.idx` > `age` ≈ `pdays`. The three strongest are all macro indicators.

---

## 3. Feature-by-feature notes

### 3.1 `age`

![age](../figures/numerical_distributions/age.png)

- Right-skewed (skew 0.79): the bulk is 32–47 (IQR), with a thin tail up to 98. 469 rows (1.1%) are above the upper fence of 69.5.
- Medians are almost equal (38 vs 37, AUC 0.49), but the relationship is **U-shaped**, so the median hides it: `yes` rate is 24.0% for clients under 25 and 39.6% for 60+, but only 9.5% for ages 30–59. Clients above the IQR fence (> 69.5) subscribe at 47.1%.
- **Implication:** the "outliers" are real, informative clients — do not remove or cap them blindly. Linear models will miss the U-shape; consider age bands or a tree model.
- *Update from DA-07:* 86% of 60+ calls were made in 2009–2010 (high-conversion years). After adjusting for the year mix the U-shape remains but is flatter (60+: 17.6%, <25: 14.9%, 40–49: 9.8%).

### 3.2 `duration` ⚠️ leakage

![duration](../figures/numerical_distributions/duration.png)

- Very right-skewed (skew 3.26, kurtosis 20.2): median 180 s, max 4,918 s; 7.2% above the 644.5 s fence.
- Strongest separation of all features (AUC 0.82; median 449 s for `yes` vs 163.5 s for `no`). The `yes` rate climbs from 0.5% in the shortest fifth of calls to 33.0% in the longest fifth.
- This is **post-call information**, so the separation is expected and **not usable** for pre-call targeting (see `docs/data_dictionary.md`). Shown here for completeness only.

### 3.3 `campaign`

![campaign](../figures/numerical_distributions/campaign.png)

- Count data with a long tail (skew 4.76, kurtosis 37): median 2, 99th percentile 14, max 56. 2,406 rows (5.8%) have more than 6 contacts (upper fence = 6). The plot clips at p99 for readability.
- `yes` clients tend to need fewer contacts (AUC 0.44). `yes` rate falls steadily from 13.0% at 1 contact to 7.5% at 5 and 3.1% at 11+.
- **Implication:** cap or log-transform for linear/distance models (e.g. cap at p99 = 14). Remember the caveat from DA-03: `campaign` includes the current call.

### 3.4 `pdays`

![pdays](../figures/numerical_distributions/pdays.png)

- 39,673 rows (96.3%) are the sentinel `999`. **The raw column must not be used as a number**: its "mean" (962.5) is meaningless.
- On the 1,515 real values: 0–27 days, median 6, with peaks at 3 and 6 days (likely fixed follow-up schedules).
- *Within* the 1,515 rows that have a real value, the number of days barely separates the classes (AUC 0.49, p = 0.38). The big signal is **whether** there is a real value: `yes` rate 63.8% for real `pdays` vs 9.3% for `999`.
- **What a real `pdays` means:** it is recorded for only 1,515 clients — 1,373 with `poutcome = success` and 142 with `failure`. The other 4,110 previously contacted clients (`previous > 0`, `poutcome = failure`) have `pdays = 999` (DA-01/DA-03). So `pdays != 999` is **not** "contacted before"; it is almost the same as `poutcome = success`.
- **Implication:** use a binary flag `pdays_recorded = (pdays != 999)` — the exact day count adds little. It largely duplicates `poutcome = success`; for "contacted before" use `previous > 0` (see DA-07: year-adjusted, contact before by itself is not a positive signal).

### 3.5 `previous`

![previous](../figures/numerical_distributions/previous.png)

- Discrete 0–7, 86.3% zeros (skew 3.83). Only 24 rows have 5+.
- Higher values among `yes` (AUC 0.61): `yes` rate 8.8% at 0, 21.2% at 1, 46.4% at 2, 59.3% at 3. Counts above 4 are tiny, so rates there are noisy.
- *Update from DA-07:* this trend is mostly a year-mix effect — clients with `previous ≥ 1` were called almost only in 2009–2010. Year-adjusted, `previous = 1` converts at 10.5% vs 10.7% for `previous = 0`. The useful signal is `poutcome = success`, not the count.
- **Implication:** treat as ordinal/capped (e.g. 0, 1, 2, 3+) or as flag `contacted_before = (previous > 0)`.

### 3.6 Macro indicators — `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`
![emp.var.rate](../figures/numerical_distributions/emp_var_rate.png)
![cons.price.idx](../figures/numerical_distributions/cons_price_idx.png)
![cons.conf.idx](../figures/numerical_distributions/cons_conf_idx.png)
![euribor3m](../figures/numerical_distributions/euribor3m.png)
![nr.employed](../figures/numerical_distributions/nr_employed.png)

- **Not continuous in practice:** 10, 26, 26, 316 and 11 distinct values. They are period snapshots shared by all calls made at the same time, so the histograms are a few tall spikes and **bimodal** (e.g. `euribor3m` is either ~1 or ~4–5, almost nothing in between).
- No IQR outliers (except 1.1% in `cons.conf.idx`), so there is nothing to "clean" — but skew/outlier numbers say little for such spiky data.
- **Strongest pre-call separation:** `yes` rows sit in the low-rate / low-employment periods. `euribor3m` < 2 → 24.5% `yes` (13,498 rows) vs 4.8% when ≥ 4; `nr.employed` < 5,100 → also 13,498 rows at 24.5%.
- **Why — and why this is not causal:** these values mostly encode *when* the call happened. Medians by derived year: `euribor3m` 4.96 (2008) → 1.29 (2009) → 0.85 (2010), while the `yes` rate rose 4.8% → 19.5% → 52.1% (DA-02). Campaign targeting and call volume changed at the same time, so the macro numbers and the outcome both move with time; we cannot tell from this data that interest rates drive subscriptions.
- `cons.conf.idx` is the weakest of the five (AUC 0.54) and its relationship is non-monotonic across bins.
- **Implications:** strong multicollinearity is expected (`emp.var.rate`–`euribor3m` r = 0.97 per DA-03; formal check in DA-06). For a random split these features will look very predictive; under a time-based hold-out they may not generalise. Keep one or two for linear models.

---

## 4. Recommendations for preprocessing and modelling

| # | Recommendation |
|---|---|
| N1 | `duration`: exclude from all pre-call models (leakage). |
| N2 | `pdays`: replace with flag `pdays_recorded = (pdays != 999)`; do not use the raw value. Do **not** call it "contacted before" (that is `previous > 0`). It mostly duplicates `poutcome = success` — test whether it adds anything on top of `poutcome`. |
| N3 | `campaign`: cap at p99 (14) or `log1p` for linear/distance models; tree models can use it raw. |
| N4 | `previous`: cap at 3 (`0, 1, 2, 3+`) or use flag `contacted_before = (previous > 0)`; check overlap with N2 and `poutcome`. Year-adjusted it adds little (DA-07) — `poutcome` carries the signal. |
| N5 | `age`: keep the high-age "outliers" (real and highly informative); use bands or splines in linear models. |
| N6 | Macro features: treat as time proxies; keep 1–2 after VIF check (DA-06) and evaluate with a time-based hold-out as well as a random split. |
| N7 | Scale numeric inputs (e.g. `StandardScaler`/`RobustScaler`) for linear/SVM/kNN — ranges differ by 3 orders of magnitude (`euribor3m` ~1–5 vs `nr.employed` ~5,000). Fit scalers on the training fold only. |

---

## 5. Limitations

- Single-feature AUC and binned rates ignore interactions; strong features here may overlap heavily (especially the macro group and `pdays`/`previous`).
- Very small groups (e.g. `previous` ≥ 5, `age` < 18) give noisy rates — counts are shown next to rates in the figures/table.
- Statistics include the 12 exact duplicate rows (cleaning decision with Aisana); they do not change any figure here at the shown precision.
- The raw CSV is not committed (`data/raw/` is in `.gitignore`).
