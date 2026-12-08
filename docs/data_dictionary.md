# Data Dictionary — Bank Marketing (`bank-additional-full.csv`)

**Sprint:** 1 · **Workstream:** DA · **Task:** DA-03
**Source:** UCI Machine Learning Repository, *Bank Marketing* (Moro, Cortez & Rita, 2014). Direct-marketing phone campaigns of a Portuguese bank, May 2008 – Nov 2010.
**File:** `data/raw/bank-additional-full.csv` (not committed) — separator `;`, 41,188 rows × 21 columns (20 inputs + target `y`). No `NaN`/empty cells; missing information is coded as the string `"unknown"` or the number `999`.
**Prediction setting:** we want to score a client **before the call is made** (pre-call targeting). Each column is marked by whether it is known at that moment.

## Legend — "Pre-call?"

| Flag | Meaning |
|---|---|
| ✅ Yes | Known before the call is dialled. Safe to use as a feature. |
| ⚠️ Yes, with caveat | Known before the call in principle, but check the note (timing or definition). |
| ❌ No — LEAKAGE | Only known after/at the end of the call. **Must not** be used in a deployable model. |
| 🎯 Target | The label we predict. |

---

## Summary table

| # | Column | Group | Type | Pre-call? |
|---:|---|---|---|---|
| 1 | `age` | Client | integer | ✅ Yes |
| 2 | `job` | Client | categorical (nominal) | ✅ Yes |
| 3 | `marital` | Client | categorical (nominal) | ✅ Yes |
| 4 | `education` | Client | categorical (ordinal-ish) | ✅ Yes |
| 5 | `default` | Client | categorical (binary + unknown) | ✅ Yes |
| 6 | `housing` | Client | categorical (binary + unknown) | ✅ Yes |
| 7 | `loan` | Client | categorical (binary + unknown) | ✅ Yes |
| 8 | `contact` | Current campaign – last contact | categorical (binary) | ✅ Yes |
| 9 | `month` | Current campaign – last contact | categorical (ordinal) | ✅ Yes |
| 10 | `day_of_week` | Current campaign – last contact | categorical (ordinal) | ✅ Yes |
| 11 | `duration` | Current campaign – last contact | integer (seconds) | ❌ **No — LEAKAGE** |
| 12 | `campaign` | Current campaign | integer (count) | ⚠️ Yes, with caveat |
| 13 | `pdays` | Previous campaign | integer (days) | ✅ Yes |
| 14 | `previous` | Previous campaign | integer (count) | ✅ Yes |
| 15 | `poutcome` | Previous campaign | categorical (nominal) | ✅ Yes |
| 16 | `emp.var.rate` | Macro-economic context | float | ⚠️ Yes, with caveat |
| 17 | `cons.price.idx` | Macro-economic context | float | ⚠️ Yes, with caveat |
| 18 | `cons.conf.idx` | Macro-economic context | float | ⚠️ Yes, with caveat |
| 19 | `euribor3m` | Macro-economic context | float | ⚠️ Yes, with caveat |
| 20 | `nr.employed` | Macro-economic context | float | ⚠️ Yes, with caveat |
| 21 | `y` | Target | categorical (binary) | 🎯 Target |

---

## 1. Client attributes

### `age`
- **Type:** integer · **Units:** years
- **Meaning:** Client's age.
- **Observed range:** 17 – 98 (median 38). 5 rows under 18, 10 rows aged 90+.
- **Special values:** none.
- **Pre-call?** ✅ Yes.

### `job`
- **Type:** categorical (nominal), 12 levels
- **Meaning:** Type of job.
- **Categories (count):** `admin.` (10,422), `blue-collar` (9,254), `technician` (6,743), `services` (3,969), `management` (2,924), `retired` (1,720), `entrepreneur` (1,456), `self-employed` (1,421), `housemaid` (1,060), `unemployed` (1,014), `student` (875), `unknown` (330).
- **Special values:** `unknown` = missing (330 rows, 0.8%). Note the trailing dot in `admin.`.
- **Pre-call?** ✅ Yes.

### `marital`
- **Type:** categorical (nominal), 4 levels
- **Meaning:** Marital status. `divorced` also covers widowed.
- **Categories (count):** `married` (24,928), `single` (11,568), `divorced` (4,612), `unknown` (80).
- **Special values:** `unknown` = missing (80 rows, 0.2%).
- **Pre-call?** ✅ Yes.

### `education`
- **Type:** categorical, 8 levels (roughly ordinal: `illiterate` < `basic.4y` < `basic.6y` < `basic.9y` < `high.school` < `professional.course` / `university.degree`)
- **Meaning:** Highest education level.
- **Categories (count):** `university.degree` (12,168), `high.school` (9,515), `basic.9y` (6,045), `professional.course` (5,243), `basic.4y` (4,176), `basic.6y` (2,292), `unknown` (1,731), `illiterate` (18).
- **Special values:** `unknown` = missing (1,731 rows, 4.2%). `illiterate` is very rare (18 rows) — consider merging.
- **Pre-call?** ✅ Yes.

### `default`
- **Type:** categorical (binary + unknown)
- **Meaning:** Does the client have credit in default?
- **Categories (count):** `no` (32,588), `unknown` (8,597), `yes` (3).
- **Special values:** `unknown` = missing (8,597 rows, **20.9%** — the largest missing share). Only 3 `yes`, so the column is almost constant; `unknown` itself may carry signal.
- **Pre-call?** ✅ Yes.

### `housing`
- **Type:** categorical (binary + unknown)
- **Meaning:** Does the client have a housing loan?
- **Categories (count):** `yes` (21,576), `no` (18,622), `unknown` (990).
- **Special values:** `unknown` = missing (990 rows, 2.4%). The same 990 rows are `unknown` in `loan`.
- **Pre-call?** ✅ Yes.

### `loan`
- **Type:** categorical (binary + unknown)
- **Meaning:** Does the client have a personal loan?
- **Categories (count):** `no` (33,950), `yes` (6,248), `unknown` (990).
- **Special values:** `unknown` = missing (990 rows, 2.4%).
- **Pre-call?** ✅ Yes.

## 2. Current campaign — last contact

> These describe the **last contact** of the current campaign, i.e. the call whose result is `y`.

### `contact`
- **Type:** categorical (binary)
- **Meaning:** Communication type used for the contact.
- **Categories (count):** `cellular` (26,144), `telephone` (15,044).
- **Special values:** none.
- **Pre-call?** ✅ Yes — the channel is chosen before dialling.

### `month`
- **Type:** categorical (ordinal), 10 levels
- **Meaning:** Month of the last contact.
- **Categories (count):** `may` (13,769), `jul` (7,174), `aug` (6,178), `jun` (5,318), `nov` (4,101), `apr` (2,632), `oct` (718), `sep` (570), `mar` (546), `dec` (182). **No `jan` or `feb`.**
- **Special values:** none. There is no year column; rows are ordered by date (May 2008 → Nov 2010), so the same month name covers different years.
- **Coverage by derived year** (year recovered from row ranges, see note below): many month–year cells are empty or tiny — e.g. `mar`, `apr`, `sep` have 0 rows in 2008; `dec` has 0 rows in 2010; `oct` 2008 has only 67 rows.
- **Pre-call?** ✅ Yes — known when the call is scheduled. Caution: strongly tied to calendar/year effects; a model trained on these months may not generalise to Jan/Feb. Kataev (2020) recommends keeping `month` for analysis only and not using it in training; the team should decide this in feature selection.

> **Derived `year` (not a column in the file).** Rows are in date order, so year can be recovered: rows 0–27,689 = 2008, 27,690–39,129 = 2009, 39,130–41,187 = 2010. The `yes` rate is 4.8% / 19.5% / 52.1% by year. Use `year` only for EDA and for time-based validation splits — not as a model feature.

### `day_of_week`
- **Type:** categorical (ordinal), 5 levels
- **Meaning:** Weekday of the last contact.
- **Categories (count):** `thu` (8,623), `mon` (8,514), `wed` (8,134), `tue` (8,090), `fri` (7,827). Weekdays only.
- **Special values:** none.
- **Pre-call?** ✅ Yes.

### `duration` ⚠️ LEAKAGE
- **Type:** integer · **Units:** seconds
- **Meaning:** Length of the last contact (call).
- **Observed range:** 0 – 4,918 s (median 180 s). 4 rows have `duration = 0`, and all 4 are `y = no`.
- **Special values:** `0` = call did not connect / no conversation, which by definition means `y = no`.
- **Pre-call?** ❌ **No — post-call, leakage-prone.** Duration is only known **after** the call ends, and it is decided together with the outcome (people who say yes stay on the line longer: median 449 s for `yes` vs 163.5 s for `no`). The UCI authors explicitly say it should be dropped for a realistic predictive model and kept only for benchmarking.
- **Rule for this project:** exclude `duration` from every deployable/pre-call model and from feature selection. If a "with-duration" benchmark is trained, label it clearly and never compare it as a candidate model.

### `campaign`
- **Type:** integer · **Units:** count of contacts
- **Meaning:** Number of contacts performed **during this campaign** for this client, **including the last contact**.
- **Observed range:** 1 – 56 (median 2). 869 rows have more than 10 contacts (long right tail).
- **Special values:** none (minimum is 1).
- **Pre-call?** ⚠️ Yes, with caveat — before dialling, the agent knows this is contact number *n*, so the value is available. But because it includes the current call, compute it as "previous contacts in this campaign + 1" at scoring time, so training and serving use the same definition.

## 3. Previous campaign

### `pdays`
- **Type:** integer · **Units:** days
- **Meaning:** Days since the client was last contacted in a **previous** campaign.
- **Observed range:** 0 – 27 for real values (1,515 rows), otherwise `999`.
- **Special values:** **`999` = client was not previously contacted** according to the UCI description (39,673 rows, 96.3%) — in this file that is not exactly true, see the consistency note below. This is a sentinel, not a real number — do **not** use it as numeric as-is (it would dominate scaling/means). Suggested handling: a binary flag `pdays_recorded = pdays != 999`, plus `pdays` set to NaN/capped for the 999 rows. (Earlier draft called this flag `was_contacted_before` — that name is wrong, see the consistency note and the derived-flags table below.)
- **Consistency note:** 4,110 rows have `pdays = 999` but `poutcome = failure` (and `previous > 0`). So `999` does not perfectly mean "never contacted"; `previous`/`poutcome` are the more reliable signals. A real `pdays` exists for 1,515 rows: 1,373 `success` + 142 `failure` — so `pdays != 999` is close to `poutcome = success`.
- **Pre-call?** ✅ Yes.

### `previous`
- **Type:** integer · **Units:** count of contacts
- **Meaning:** Number of contacts performed **before this campaign** for this client.
- **Observed range:** 0 – 7 (35,563 rows = 0).
- **Special values:** `0` = no prior contact (matches `poutcome = nonexistent` exactly).
- **Pre-call?** ✅ Yes.

### `poutcome`
- **Type:** categorical (nominal), 3 levels
- **Meaning:** Outcome of the previous marketing campaign.
- **Categories (count):** `nonexistent` (35,563), `failure` (4,252), `success` (1,373).
- **Special values:** `nonexistent` = no previous campaign for this client (not a missing value). Strongest pre-call signal: 65.1% of `success` clients subscribed vs 11.3% overall (raw; 25.4% after adjusting for the year mix — still the strongest, DA-07). Note: `failure` (14.2% raw) is **below** `nonexistent` inside every year — see `reports/findings/customer_segments.md` §4.3.
- **Pre-call?** ✅ Yes.

## 4. Social and economic context

> These are national (Portugal) indicators attached by the date of the contact, so the same value is shared by all calls in the same period. They have few distinct values and are highly correlated with each other (and with time), so they partly act as a "date" proxy.
>
> **Pearson correlations (computed on the full file):**
>
> | Pair | r |
> |---|---:|
> | `emp.var.rate` – `euribor3m` | 0.97 |
> | `euribor3m` – `nr.employed` | 0.95 |
> | `emp.var.rate` – `nr.employed` | 0.91 |
> | `emp.var.rate` – `cons.price.idx` | 0.78 |
> | `cons.price.idx` – `euribor3m` | 0.69 |
>
> Correlation with `y` (yes = 1): `nr.employed` −0.35, `euribor3m` −0.31, `emp.var.rate` −0.30, `cons.price.idx` −0.14, `cons.conf.idx` +0.05. Calls made in "worse" economic periods (lower rates, fewer employed) converted better — but inside each year these correlations are close to zero (DA-06), so they mostly reflect *when* the call was made, not a causal effect. See `reports/findings/economic_analysis.md`.

### `emp.var.rate`
- **Type:** float · **Units:** percent (quarterly indicator)
- **Meaning:** Employment variation rate.
- **Observed range:** −3.4 – 1.4 (10 distinct values).
- **Special values:** none.
- **Pre-call?** ⚠️ Yes, with caveat — quarterly figure; at real call time the current quarter may not be published yet. In production use the latest **published** value (lagged).

### `cons.price.idx`
- **Type:** float · **Units:** index points (monthly indicator)
- **Meaning:** Consumer price index.
- **Observed range:** 92.201 – 94.767 (26 distinct values).
- **Special values:** none.
- **Pre-call?** ⚠️ Yes, with caveat — monthly, use the last published month.

### `cons.conf.idx`
- **Type:** float · **Units:** index points (monthly indicator; negative = pessimism)
- **Meaning:** Consumer confidence index.
- **Observed range:** −50.8 – −26.9 (26 distinct values).
- **Special values:** none (all values are negative by nature of the index).
- **Pre-call?** ⚠️ Yes, with caveat — monthly, use the last published month.

### `euribor3m`
- **Type:** float · **Units:** percent (daily indicator)
- **Meaning:** Euribor 3-month interest rate.
- **Observed range:** 0.634 – 5.045 (316 distinct values).
- **Special values:** none.
- **Pre-call?** ⚠️ Yes, with caveat — daily rate; use the previous day's value at scoring time.

### `nr.employed`
- **Type:** float · **Units:** thousands of employees (quarterly indicator)
- **Meaning:** Number of employees.
- **Observed range:** 4,963.6 – 5,228.1 (11 distinct values).
- **Special values:** none.
- **Pre-call?** ⚠️ Yes, with caveat — quarterly, use the latest published value.

## 5. Target

### `y`
- **Type:** categorical (binary)
- **Meaning:** Has the client subscribed to a term deposit?
- **Categories (count):** `no` (36,548 = 88.73%), `yes` (4,640 = 11.27%). Positive class = `yes`.
- **Special values:** none; no missing values.
- **Pre-call?** 🎯 Target (known only after the call). See `reports/findings/target_imbalance.md` for imbalance analysis.

---

## Data-quality notes (for the cleaning workstream)

| Issue | Columns | Rows | Suggested action |
|---|---|---:|---|
| `"unknown"` used as missing | `job`, `marital`, `education`, `default`, `housing`, `loan` | 330 / 80 / 1,731 / 8,597 / 990 / 990 | Keep `unknown` as its own category (it can be informative), or impute; decide per model. |
| Sentinel `999` | `pdays` | 39,673 | Create `pdays_recorded` flag (not "contacted before"); don't treat 999 as a number. |
| Leakage | `duration` | all | Drop for pre-call models. |
| Exact duplicate rows | all | 12 | Removed before the model split (DE-03, Aisana; see `docs/data_pipeline.md`). |
| Near-constant | `default` (`yes` = 3) | — | Consider binary `default_unknown` instead. |
| Highly correlated macro features | `emp.var.rate`, `euribor3m`, `nr.employed` | — | Check correlation/VIF; keep one or two for linear models. |
| Rare categories | `education = illiterate` (18) | — | Merge with `basic.4y` or "other". |
| Time drift / uneven sampling | `month` (+ derived year) | — | 67% of rows are 2008; `yes` rate 4.8% → 52.1% by 2010; some month–year cells empty. Use a time-based hold-out as an extra check. |

**Reference:** A. Kataev, *UCI Bank Marketing Dataset, Part 1: Exploratory Data Analysis* (Medium). Same file as ours; year split and correlation figures were re-checked on our copy of the data.

## Derived flags — agreed names (use these in all workstreams)

| Name | Definition | Rows = 1 / yes | Meaning | Note |
|---|---|---:|---|---|
| `contacted_before` | `previous > 0` | 5,625 | client was contacted in an earlier campaign | Same as `poutcome != nonexistent`. Year-adjusted it is **not** a positive signal by itself (DA-07). |
| `pdays_recorded` | `pdays != 999` | 1,515 | a day count since last contact exists | ≈ `poutcome = success` (1,373 of 1,515). **Not** the same as `contacted_before`. |
| `default_unknown` | `default == "unknown"` | 8,597 | credit-default status not known | Replaces the 3-level `default` (DA-05 C2). |
| `year` | derived from row order (`src/analysis/time_utils.py`) | — | 2008 / 2009 / 2010 | Analysis and time-based validation only — **not** a model feature. |

## If the team uses `bank-full.csv` instead

The older 45,211-row file has 17 columns. Differences from this dictionary:
- **Not present:** `day_of_week` and the five macro-economic columns.
- **Extra columns:** `balance` (average yearly balance, euros; can be negative — ✅ pre-call) and `day` (day of month of last contact, 1–31 — ✅ pre-call).
- `pdays` uses **`-1`** (not 999) for "not previously contacted"; `poutcome` uses `unknown`/`other` instead of `nonexistent`.
- `duration` is the same leakage column and must be excluded the same way.
