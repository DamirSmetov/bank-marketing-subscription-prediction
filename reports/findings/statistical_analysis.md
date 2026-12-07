# DA-09 — Statistical Significance of Selected Features

**Sprint:** 4 · **Workstream:** DA · **Task:** DA-09 (issue #25)
**Dataset:** UCI Bank Marketing, `bank-additional-full.csv` (41,188 rows; base `yes` rate 11.27%)
**Reproduce:** `python -m src.analysis.statistical_analysis --data data/raw/bank-additional-full.csv` (≈ 2 s)
**Outputs:** `reports/tables/statistical_tests.csv` (all statistics, raw and adjusted p-values), `reports/tables/statistical_tests_by_year.csv` (per-year odds ratios), `reports/figures/statistical_effects.png`
**Tests:** `pytest tests/test_statistical_analysis.py` (Mantel–Haenszel, CMH and Breslow–Day were also cross-checked against `statsmodels.StratifiedTable`: identical to 4 decimals)

> **Short answer.** With 41k rows almost every difference is "significant", so the useful questions are *how big* and *does it survive the time trend*. After adjusting for year (Mantel–Haenszel) and for 20 tests (Holm), **13 of 15 group contrasts remain significant**, but the effects are often **2–4× smaller** than the raw numbers. `poutcome = success` stays by far the strongest (year-adjusted OR 5.6, +15 pp). "Contacted before" shrinks from +17.8 pp to +0.5 pp, `poutcome = failure` **reverses** (from +5.4 pp to −3.1 pp), and `housing` loses its raw significance. Row-level tests of macro indicators are not valid (see DA-08: 24–26 independent snapshots). For most groups the effect is **not the same in every year**: it is concentrated in 2009.

---

## 1. Selected relationships

"Selected" = the relationships that earlier DA work and the final model put forward, plus three expected-weak controls. Selection was made before running these tests, but it was informed by EDA on the **same data**, so p-values are optimistic (see §6).

| Relationship | Why selected |
|---|---|
| `poutcome = success` vs other | DA-05 strongest (V = 0.32), top SHAP feature |
| `poutcome = failure` vs `nonexistent` | DA-07: reverses after year adjustment |
| contacted before (`previous > 0`) vs never | DA-04/DA-07: large raw effect, ≈ 0 year-adjusted |
| `contact = cellular` vs `telephone` | DA-05 (V = 0.14), top-3 SHAP |
| age 60+ vs 25–59, age < 25 vs 25–59 | DA-04/DA-07: U-shaped age effect |
| `job` = retired / student / blue-collar vs other | DA-05/DA-07 best and worst large groups |
| `default = unknown` vs `no` | DA-05: the `unknown` level is the signal |
| `education = university.degree` vs other | DA-07: small but stable |
| `campaign ≥ 6` vs 1–5 contacts | DA-04/DA-07: diminishing returns |
| `housing`, `loan`, `day_of_week = mon` | DA-05 weak features — expected-weak controls |
| numeric: `age`, `campaign`, `previous` | DA-04 |
| numeric: `euribor3m`, `nr.employed` (row level) | Top SHAP features — included only to show why a row-level test is invalid for them |

---

## 2. Methods and assumptions

| Step | Method | Why |
|---|---|---|
| Group rates | 95% **Wilson** interval | Correct coverage for small n and extreme rates (same as DA-05/DA-07) |
| Raw effect size | **Risk difference** (pp) with Newcombe hybrid-score CI; **odds ratio** with Woolf CI | RD is what the business sees (extra subscriptions per 100 calls); OR is comparable across years with very different base rates |
| Raw test | Pearson χ² on the 2×2 table (Fisher exact if any expected count < 5 — not needed here) | Standard test of independence |
| **Year adjustment** | **Mantel–Haenszel** common OR (Robins–Breslow–Greenland CI) and **Cochran–Mantel–Haenszel** test, strata = derived year 2008/2009/2010; **year-standardised RD** (both sides given the whole file's year mix, as in DA-07) | The yes-rate rose 10× over time and groups were called in different years (DA-02/06/07/08). Without stratifying, a test mostly measures *when* a group was called |
| Is the effect the same every year? | **Breslow–Day** test of equal ORs across years (BH-adjusted) | A pooled OR hides effects that exist only in one year |
| Numeric features | **Mann–Whitney U** with **AUC** (= P(value of a `yes` > value of a `no`)) and rank-biserial r = 2·AUC − 1, Hanley–McNeil CI; year-stratified **van Elteren** test and size-weighted within-year AUC | Skewed, discrete distributions (DA-04) — no normality assumption |
| Multiple comparisons | All 20 tests form one family. **Holm** (controls the family-wise error rate) is the main correction; **Benjamini–Hochberg** (false discovery rate) is also reported. Applied separately to raw and year-adjusted p-values | Holm and BH lead to the same decision for every test here |
| Practical relevance | "Relevant" = year-adjusted RD ≥ 2 pp **and** MH OR outside 0.8–1.25 (contrasts); within-year AUC outside 0.45–0.55 (numeric) | With n = 41k, p-values alone do not separate important from trivial effects |

Assumptions to keep in mind: rows are treated as independent **within** a year, but calls in the same month share the campaign and macro context (DA-06), so CIs are somewhat too narrow; year adjustment removes the **year-mix** effect only, not month-level or unrecorded targeting changes (DA-08 §4).

---

## 3. Results — group contrasts

![Raw vs year-adjusted odds ratios](../figures/statistical_effects.png)

RD = risk difference (group − reference); MH = Mantel–Haenszel (year-adjusted). Holm p-values adjust for all 20 tests.

| Relationship | n group | Rate group / ref. | Raw RD, pp (95% CI) | Raw OR | Year-adj. RD, pp | MH OR (95% CI) | Holm p (raw) | Holm p (year-adj.) | OR varies by year? | Verdict |
|---|---:|---|---|---:|---:|---|---:|---:|:---:|---|
| poutcome = success vs other | 1,373 | 65.1% / 9.4% | +55.7 (+53.1, +58.2) | 17.97 | **+15.4** | **5.62** (4.94–6.39) | < 1e-10 | < 1e-10 | yes | holds after year adjustment |
| poutcome = failure vs nonexistent | 4,252 | 14.2% / 8.8% | +5.4 (+4.3, +6.5) | 1.71 | **−3.1** | 0.65 (0.59–0.72) | < 1e-10 | < 1e-10 | no | holds — **direction reverses** |
| contacted before (previous > 0) vs never | 5,625 | 26.6% / 8.8% | +17.8 (+16.6, +19.0) | 3.75 | **+0.5** | 1.23 (1.13–1.34) | < 1e-10 | 4.0e-06 | yes | significant but small after year adjustment |
| contact = cellular vs telephone | 26,144 | 14.7% / 5.2% | +9.5 (+8.9, +10.1) | 3.13 | +4.1 | 1.66 (1.52–1.82) | < 1e-10 | < 1e-10 | yes | holds after year adjustment |
| age 60+ vs 25–59 | 1,193 | 39.6% / 10.0% | +29.5 (+26.8, +32.3) | 5.86 | +6.9 | 2.13 (1.87–2.43) | < 1e-10 | < 1e-10 | yes | holds after year adjustment |
| age < 25 vs 25–59 | 1,068 | 24.0% / 10.0% | +13.9 (+11.4, +16.6) | 2.82 | +4.2 | 1.55 (1.32–1.81) | < 1e-10 | < 1e-10 | yes | holds after year adjustment |
| job = retired vs other | 1,720 | 25.2% / 10.7% | +14.6 (+12.6, +16.7) | 2.83 | +5.9 | 1.78 (1.56–2.02) | < 1e-10 | < 1e-10 | yes | holds after year adjustment |
| job = student vs other | 875 | 31.4% / 10.8% | +20.6 (+17.6, +23.8) | 3.77 | +5.3 | 1.57 (1.34–1.84) | < 1e-10 | < 1e-10 | yes | holds after year adjustment |
| job = blue-collar vs other | 9,254 | 6.9% / 12.5% | −5.6 (−6.3, −5.0) | 0.52 | −3.7 | 0.61 (0.56–0.67) | < 1e-10 | < 1e-10 | yes | holds after year adjustment |
| default = unknown vs no | 8,597 | 5.2% / 12.9% | −7.7 (−8.3, −7.1) | 0.37 | −3.9 | 0.61 (0.55–0.68) | < 1e-10 | < 1e-10 | yes | holds after year adjustment |
| education = university.degree vs other | 12,168 | 13.7% / 10.2% | +3.5 (+2.8, +4.2) | 1.40 | +2.5 | 1.31 (1.22–1.40) | < 1e-10 | < 1e-10 | yes | holds after year adjustment |
| campaign ≥ 6 vs 1–5 contacts | 3,385 | 5.5% / 11.8% | −6.3 (−7.1, −5.4) | 0.44 | −4.7 | 0.62 (0.53–0.72) | < 1e-10 | < 1e-10 | yes | holds after year adjustment |
| housing = yes vs no (expected weak) | 21,576 | 11.6% / 10.9% | +0.7 (+0.1, +1.4) | 1.08 | −0.2 | 0.97 (0.91–1.04) | 0.048 | 1.000 | no | only raw — explained by year mix |
| loan = yes vs no (expected weak) | 6,248 | 10.9% / 11.3% | −0.4 (−1.2, +0.5) | 0.96 | −0.3 | 0.96 (0.88–1.06) | 0.348 | 1.000 | no | no evidence |
| day_of_week = mon vs other (expected weak) | 8,514 | 9.9% / 11.6% | −1.7 (−2.4, −0.9) | 0.84 | −2.2 | 0.76 (0.70–0.83) | 6.4e-05 | < 1e-10 | yes | holds after year adjustment (borderline size) |

Main points:
1. **Effects shrink, but the ranking of groups stays.** Year-adjusted RDs are 23–71% of the raw ones for the positive groups; the order (previous success ≫ age 60+ > retired > students > young > cellular > university) is unchanged. This matches the year-adjusted segment rates in DA-07.
2. **Two raw findings are mostly time artefacts.** "Contacted before" (+17.8 → +0.5 pp, MH OR 1.23 — significant but below the relevance rule) and `poutcome = failure` (+5.4 → −3.1 pp: a previous failure is a **negative** sign inside every year, OR 0.64–0.70 in each year). Their raw advantage came from being called mostly in 2009–2010.
3. **Controls behave as expected, with one surprise.** `housing` (raw Holm p = 0.048) disappears after adjustment, `loan` never shows anything. Monday is **lower** inside every year (MH OR 0.76, −2.2 pp, just above the 2 pp rule); DA-05 called `day_of_week` weak because the overall Cramér's V is small (0.023), and that remains true for the feature as a whole.
4. **The effect is often year-specific.** Breslow–Day rejects a common OR for 12 of 15 contrasts. Typical pattern (`statistical_tests_by_year.csv`):

| Contrast | OR 2008 | OR 2009 | OR 2010 |
|---|---:|---:|---:|
| job = blue-collar vs other | 0.96 | **0.39** | 0.88 |
| default = unknown vs no | 0.84 | **0.33** | 1.16 |
| age 60+ vs 25–59 | 1.21 | **2.99** | 1.29 |
| job = retired vs other | 1.24 | **2.54** | 1.13 |
| contacted before vs never | 0.75 | 1.17 | **1.64** |
| contact = cellular vs telephone | 1.48 | 1.45 | **3.44** |
| poutcome = failure vs nonexistent | 0.70 | 0.64 | 0.65 |

Many client-profile effects are strong **only in 2009** and close to 1 in 2008 (67% of the data). The pooled MH OR is an average over these years, not a constant law. For a model trained on all years, this is a warning that client-profile effects may not transfer one-to-one to a new campaign.

---

## 4. Results — numeric features

| Feature | Median yes / no | AUC (95% CI) | Rank-biserial | Within-year AUC | Holm p (raw) | Holm p (year-adj., van Elteren) | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| age | 37 / 38 | 0.489 (0.480–0.498) | −0.022 | 0.488 | 0.048 | 1.000 | only raw — but see note |
| campaign | 2 / 2 | 0.445 (0.436–0.453) | −0.110 | 0.482 | < 1e-10 | < 1e-10 | significant but small after year adjustment |
| previous | 0 / 0 | 0.609 (0.600–0.618) | +0.219 | 0.508 | < 1e-10 | < 1e-10 | significant but small after year adjustment |
| euribor3m (row level) | 1.266 / 4.857 | 0.257 (0.250–0.263) | −0.487 | 0.493 | < 1e-10 | < 1e-10 | **row-level test not valid** |
| nr.employed (row level) | 5,099.1 / 5,195.8 | 0.251 (0.245–0.257) | −0.498 | 0.487 | < 1e-10 | < 1e-10 | **row-level test not valid** |

- **`age`**: Mann–Whitney looks for a *shift*, and there is none — the age effect is **U-shaped** (young and old both higher, §3). The rank test is the wrong tool for it; the binary contrasts are the right one (both age contrasts hold after adjustment).
- **`campaign`**: more contacts → lower rate, but within a year the AUC is only 0.48 (rank-biserial ≈ −0.04). Real but weak; the business-relevant form is the ≥ 6 contacts contrast (−4.7 pp).
- **`previous`**: AUC 0.61 → 0.51 within year — the same story as "contacted before".
- **Macro indicators**: the row-level p < 1e-10 treats 41k clients as 41k independent observations of the economy. There are only 26 macro snapshots (DA-06), and **within a year the AUC is ≈ 0.49** — no separation. The valid analysis is at period level (DA-08 §3): ρ = −0.84 across periods, but a month counter gives +0.83 and the within-year, mix-adjusted link is not significant.

---

## 5. Cautious interpretation

- **Significant ≠ important.** With n = 41k, Holm-adjusted p < 1e-10 is reached by effects of 2–3 pp. Read the effect size columns first.
- **Associations only.** A retiree is not more likely to subscribe *because* they are retired; age, channel, prior relationship with the bank and the period are all intertwined.
- **Year adjustment is not full adjustment.** It removes the 2008/2009/2010 mix, not month-level changes, campaign strategy or repeated contacts of the same client (no client ID).
- **Each contrast is one-vs-reference, not "controlling for everything else".** For example, retirees are also mostly 60+, so the age 60+ and retired effects overlap. The multivariable picture is the model (DA-11).
- **Optimistic p-values.** The relationships were chosen after EDA on the same data, so this is not a confirmatory test; it shows which earlier findings are robust to time and multiple testing.

---

## 6. Limitations

- Year derived from row order (`src/analysis/time_utils.py`); 2010 has only 2,058 calls, so its per-year ORs have wide CIs.
- Rows within a month share context → standard errors are somewhat underestimated (no cluster correction; only 26 clusters exist).
- Breslow–Day is used without Tarone's correction (a negligible difference with these stratum sizes).
- The family of 20 tests includes the two invalid row-level macro tests; this makes Holm slightly more conservative for the others, which does not change any decision.
- The 12 exact duplicates are kept for consistency with DA-01…DA-08 (no change at the shown precision).

---

## 7. Recommendations

| # | Recommendation | For |
|---|---|---|
| S1 | Report segment effects **year-adjusted** (MH OR / standardised RD), not raw; raw RDs overstate them by up to 4×. | DA-11, DA-12, DA-13 |
| S2 | Do not present "contacted before" as a positive signal; `poutcome = failure` is a **negative** sign inside every year. | DA-12 |
| S3 | Strongest, most stable targeting signals: `poutcome = success`, cellular contact; age 60+ / retired / students hold up but vary by year. | DA-12 |
| S4 | Stop after about 5 contacts in a campaign: ≥ 6 contacts is −4.7 pp after year adjustment. | DA-12 |
| S5 | Never quote row-level p-values for macro indicators; use the period-level analysis (DA-08). | DA-11, DA-14 |
| S6 | Because many effects differ by year, any claim about a new campaign should be checked with time-aware validation (DA-10). | ML, DA-11 |
