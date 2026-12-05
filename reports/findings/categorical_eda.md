# DA-05 — Categorical Feature Distributions

**Sprint:** 2 · **Workstream:** DA · **Task:** DA-05 (issue #11)
**Dataset:** UCI Bank Marketing, `bank-additional-full.csv` (41,188 rows; 10 categorical predictors)
**Reproduce:** `python -m src.analysis.categorical_eda --data data/raw/bank-additional-full.csv`
**Outputs:** `reports/figures/categorical_distributions/*.png` (one per feature + `association_overview.png`), `reports/tables/categorical_levels.csv` (one row per level), `reports/tables/categorical_summary.csv` (one row per feature)
**Tests:** `pytest tests/test_categorical_eda.py`

> **No causal claims.** Every rate below is an observed association in this file. A level with a high `yes` rate is a group where subscription was *more common*, not a group that subscribes *because of* that attribute. Several of the strongest patterns are tied to **when** the call happened (2008 vs 2009–2010), see §4.

---

## 1. Method

- **Frequency:** count and share of each level.
- **Rare level:** fewer than **100 rows** or less than **1%** of rows. Rates for rare levels are unreliable.
- **`unknown`:** the dataset's missing-value code (no NaN in the file, see DA-01).
- **Target rate:** % of `y = yes` within the level, with a **95% Wilson confidence interval** (shown as error bars), and **lift** = level rate / base rate (11.27%).
- **Association strength:** chi-square test of independence and **bias-corrected Cramér's V** (0 = none, 1 = perfect). With 41k rows almost any difference is "significant", so we rank by V, not by p-value.

![Association overview](../figures/categorical_distributions/association_overview.png)

---

## 2. Summary table

| Feature | Levels | Top level (share) | Rare levels | `unknown` | `yes` rate range | Cramér's V | χ² p |
|---|---:|---|---|---:|---|---:|---:|
| `poutcome` | 3 | nonexistent (86.3%) | — | 0% | 8.8% – 65.1% | **0.320** | < 1e-300 |
| `month` | 10 | may (33.4%) | dec (182) | 0% | 6.4% – 50.5% | **0.274** | < 1e-300 |
| `job` | 12 | admin. (25.3%) | unknown (330) | 0.8% | 6.9% – 31.4% | 0.152 | 4e-199 |
| `contact` | 2 | cellular (63.5%) | — | 0% | 5.2% – 14.7% | 0.145 | 9e-190 |
| `default` | 3 | no (79.1%) | yes (3) | **20.9%** | 0% – 12.9% | 0.099 | 5e-89 |
| `education` | 8 | university.degree (29.5%) | illiterate (18) | 4.2% | 7.8% – 22.2% | 0.067 | 3e-38 |
| `marital` | 4 | married (60.5%) | unknown (80) | 0.2% | 10.2% – 15.0% | 0.054 | 2e-26 |
| `day_of_week` | 5 | thu (20.9%) | — | 0% | 10.0% – 12.1% | 0.023 | 3e-5 |
| `housing` | 3 | yes (52.4%) | — | 2.4% | 10.8% – 11.6% | 0.009 | 0.058 |
| `loan` | 3 | no (82.4%) | — | 2.4% | 10.8% – 11.3% | 0.000 | 0.58 |

Per-level numbers (count, share, `yes` count, rate, CI, lift) for all 53 levels are in `reports/tables/categorical_levels.csv`.

---

## 3. Feature-by-feature notes

### 3.1 `poutcome` — strongest association (V = 0.32)

![poutcome](../figures/categorical_distributions/poutcome.png)

| Level | Count | `yes` rate (95% CI) | Lift |
|---|---:|---|---:|
| nonexistent | 35,563 | 8.8% (8.5–9.1) | 0.78 |
| failure | 4,252 | 14.2% (13.2–15.3) | 1.26 |
| success | 1,373 | **65.1%** (62.6–67.6) | **5.78** |

- Clients whose previous campaign ended in `success` subscribed far more often.
- `failure` looks above base overall (14.2%), but **this is a year-mix artefact** (update from DA-07): inside every derived year `failure` converts *below* `nonexistent` (2008: 3.4% vs 4.9%; 2009: 12.9% vs 18.7%; 2010: 34.6% vs 44.8%). Previous contact by itself is not a positive signal — the outcome is. See `reports/findings/customer_segments.md` §4.3.
- `nonexistent` matches `previous = 0` exactly, and `success` always has a real `pdays` — so `poutcome`, `previous` and `pdays` carry largely the **same information** (DA-04 §3.4–3.5). Don't count it three times when interpreting importance.

### 3.2 `month` — second strongest, but mostly a time effect (V = 0.27)

![month](../figures/categorical_distributions/month.png)

- Very uneven volume: `may` alone is 33.4% of calls; `mar`, `sep`, `oct`, `dec` together are only 4.9%. No `jan`/`feb` at all.
- The low-volume months have very high rates (mar 50.5%, dec 48.9%, sep 44.9%, oct 43.9%) and `may` the lowest (6.4%).
- **Not a seasonal law.** 96% of the calls in mar/sep/oct/dec come from 2009–2010 (the high-conversion years), while 56% of `may` calls are from 2008. The month column mixes calendar and year effects (see §4). `dec` is rare (182 rows; CI 41.7–56.1%).

### 3.3 `job` (V = 0.15)

![job](../figures/categorical_distributions/job.png)

- 12 levels; top three (admin., blue-collar, technician) = 64% of rows.
- Highest rates: **student 31.4%** (lift 2.79) and **retired 25.2%** (lift 2.24); lowest: **blue-collar 6.9%**, services 8.1%, entrepreneur 8.5%.
- Student (median age 25) and retired (median age 59) mirror the U-shape of `age` in DA-04 §3.1 — `job` and `age` overlap.
- `unknown` (330 rows, 0.8%) is rare with a rate (11.2%) equal to base — little information.

### 3.4 `contact` (V = 0.14)

![contact](../figures/categorical_distributions/contact.png)

- `cellular` 63.5% of calls, 14.7% `yes`; `telephone` 36.5%, 5.2% `yes`.
- Part of this gap is again timing: the cellular share rose from 50% (2008) to 92% (2009), the high-conversion year. Within each year cellular is still higher (2008: 5.7% vs 3.9%; 2009: 19.9% vs 14.6%), but the gap shrinks. Channel choice may also reflect which clients the bank chose to call by mobile.

### 3.5 `default` — the `unknown` level is the signal (V = 0.10)

![default](../figures/categorical_distributions/default.png)

- Essentially two levels: `no` (79.1%, 12.9% `yes`) and `unknown` (**20.9%** — the largest missing share in the data, 5.2% `yes`). Only **3** rows are `yes` (all `y = no`; CI 0–56%).
- The `unknown` share drops from 25.9% (2008) to 2.1% (2010), so it partly encodes time as well.
- **Implication:** treat as binary `default_unknown`; the `yes` level is too rare to learn from.

### 3.6 `education` (V = 0.07)

![education](../figures/categorical_distributions/education.png)

- Shown in natural order. `university.degree` (29.5%) and `high.school` (23.1%) dominate.
- Rates are mostly near base (7.8% for basic.9y to 13.7% for university.degree). `unknown` (4.2%) has 14.5% — slightly above base, so it is not just noise.
- `illiterate` has **18 rows** (rate 22.2% but CI 9.0–45.2%) — not interpretable; merge into `basic.4y` or an "other/basic" group.

### 3.7 `marital` (V = 0.05)

![marital](../figures/categorical_distributions/marital.png)

- `single` 14.0% vs `married` 10.2% and `divorced` 10.3%. Singles are younger (median age 32 vs 41 for married), so this probably overlaps with `age`/`job=student`.
- `unknown` = 80 rows (rare; CI 8.8–24.4%) — merge into the most frequent level or keep as `unknown` with care.

### 3.8 `day_of_week` (V = 0.02)

![day_of_week](../figures/categorical_distributions/day_of_week.png)

- Calls are spread evenly (19–21% per weekday). Rates 10.0% (mon) – 12.1% (thu). Statistically detectable with 41k rows (p = 3e-5) but **practically weak**.

### 3.9 `housing` and `loan` — no meaningful association (V ≈ 0)

![housing](../figures/categorical_distributions/housing.png)
![loan](../figures/categorical_distributions/loan.png)

- All levels sit within ±0.5 pp of base (housing p = 0.058, loan p = 0.58).
- The same **990 rows** are `unknown` in both columns (2.4%).
- **Implication:** candidates for dropping in feature selection, or at least not expected to help much on their own (interactions untested here).

---

## 4. Cross-cutting observations

1. **Time confounding.** `month`, `contact` and `default=unknown` all shift strongly between 2008 and 2009–2010, the same period in which the `yes` rate rose from 4.8% to 52.1% (DA-02). Their raw associations with `y` therefore partly reflect *when* the call was made. A time-based hold-out (DA-02 R7) is the honest test of whether these patterns generalise.
2. **Redundancy.** `poutcome` ↔ `previous` ↔ `pdays` (overlapping previous-campaign information: `previous > 0` = `poutcome != nonexistent`; `pdays != 999` ≈ `poutcome = success`); `job` ↔ `age` ↔ `marital` (life stage). Expect correlated importance in models.
3. **`unknown` is not always noise.** It is informative for `default` (lower rate) and mildly for `education` (higher rate), uninformative for `job`, `housing`, `loan`.
4. **Rare levels** (`default=yes` 3, `education=illiterate` 18, `marital=unknown` 80, `dec` 182, `job=unknown` 330) should be merged or handled by the encoder (e.g. `min_frequency` in `OneHotEncoder`) to avoid unstable estimates.

---

## 5. Recommendations for preprocessing and modelling

| # | Recommendation |
|---|---|
| C1 | Keep `unknown` as its own category (do not impute) for `default` and `education`; it carries signal. |
| C2 | `default`: encode as binary `default_unknown` (drop the 3-row `yes` level or merge into `unknown`). |
| C3 | Merge rare levels: `education=illiterate` → `basic.4y`; `marital=unknown` → `married` (mode) or keep with `min_frequency`. |
| C4 | One-hot encode nominal features (`job`, `marital`, `contact`, `poutcome`, `month`, `day_of_week`); `education` may be ordinal-encoded for linear models, with `unknown` as a separate flag. |
| C5 | `month`: decide in feature selection whether to keep it (strong but time-confounded; no `jan`/`feb` in training data). Evaluate with and without it on a time-based split. |
| C6 | `housing`, `loan`, `day_of_week`: weak — candidates to drop or test via ablation. |
| C7 | When target-encoding any categorical, fit it **inside the training fold only** to avoid leakage. |

---

## 6. Limitations

- Univariate view only; interactions (e.g. `job × age`, `contact × year`) are not modelled here.
- Wilson CIs assume independent rows; calls in the same period share macro conditions, so true uncertainty is somewhat larger.
- Includes the 12 exact duplicate rows (cleaning decision with Aisana); they do not change any figure here at the shown precision.
- The raw CSV is not committed (`data/raw/` is in `.gitignore`).
