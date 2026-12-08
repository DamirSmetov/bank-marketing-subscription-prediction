# DA-08 — Interpretation of Economic Factors and Research Questions

**Sprint:** 3 · **Workstream:** DA · **Task:** DA-08 (issue #18)
**Dataset:** UCI Bank Marketing, `bank-additional-full.csv` (41,188 rows; base `yes` rate 11.27%)
**Reproduce:** `python -m src.analysis.economic_interpretation --data data/raw/bank-additional-full.csv` (≈ 10 s)
**Outputs:** `reports/figures/economic_interpretation.png`, `reports/tables/economic_interpretation_years.csv`, `reports/tables/economic_interpretation_periods.csv`, `reports/tables/economic_interpretation_period_assoc.csv`, `reports/tables/economic_interpretation_mix.csv`
**Tests:** `pytest tests/test_economic_interpretation.py`
**Builds on:** DA-02 (time trend), DA-05/DA-07 (period markers, year-adjusted segments), DA-06 (macro indicators), DE-06 `feature_engineering.md` (macro toggle), modeling results (`modeling_results.md`, `with_macro/…/model_explainability.md`), DA-09 (`statistical_analysis.md`), DA-10 (`economic_feature_comparison.md`).

> **Short answer.** The macro indicators are strongly linked to subscription, but the data cannot tell the effect of the economy apart from the effect of *when* the call was made. The 26 macro "snapshots" are a calendar (η² = 1.00), a plain month counter is as strongly related to the period yes-rate as `euribor3m` (ρ = +0.83 vs −0.84), and inside a year the link to the period effect is not significant for any indicator. Part of the 2008 → 2010 rise comes from *who* was called (up to ≈ 35–48% under the best reference year); the rest is a period effect in which economy, campaign strategy and other month-level changes are mixed together. **For pre-call targeting the indicators should be treated as period markers, not as drivers.**

---

## 1. What was added in this task

DA-06 established the facts (collinearity, η² = 1, within-year correlation ≈ 0). DA-08 adds three pieces of evidence needed to answer the research questions:

| # | Analysis | Question it answers |
|---|---|---|
| A | **Composition decomposition** — a logistic regression on client/campaign features only (no macro, no `month`, no year, no `duration`) is fitted on one *reference year* and applied to every row. Its average in a year = the yes-rate that year's client mix would give under the reference year's conditions. | How much of the rise over time is *who* was called, and how much is left for the period? |
| B | **Period-level association** — one point per year-month (24 periods with ≥ 100 calls), Spearman ρ with bootstrap CI, with a **calendar placebo** (month counter) for comparison, overall and within year. | How strong is the link when each macro snapshot counts once (honest sample size)? Does any indicator beat the calendar? |
| C | **Mix shift** — share of key groups in each year. | Which confounders changed at the same time as the economy? |

---

## 2. Composition: who was called vs when

![Observed vs mix-expected rate](../figures/economic_interpretation.png)

`reports/tables/economic_interpretation_years.csv`:

| Reference year (model fitted on) | Year | Calls | Observed yes-rate | Expected from client mix | Gap (pp) | Share of the change explained by mix |
|---|---|---:|---:|---:|---:|---:|
| 2008 | 2009 | 11,440 | 19.5% | 5.4% | +14.1 | 4% |
| 2008 | 2010 | 2,058 | 52.1% | 4.6% | +47.6 | ≈ 0% |
| **2009** | 2008 | 27,690 | 4.8% | 14.3% | −9.5 | **35%** |
| **2009** | 2010 | 2,058 | 52.1% | 35.0% | +17.1 | **48%** |

How to read it:
- With **2009** as reference (the only year in which every client group is well represented), the client mix reproduces about **a third** of the 2008 → 2009 difference and about **half** of the 2009 → 2010 difference. The rest (log-odds gap −1.19 for 2008, +0.70 for 2010) is a **period effect**.
- With **2008** as reference the mix seems to explain nothing, but this model is unreliable: in 2008 `poutcome = success` is only 0.1% of calls (35 rows) and previously contacted clients 2.7%, so it cannot price the groups that dominate 2009–2010. We report it for transparency, not as the main estimate.
- Per month (figure), the gap is negative in all large 2008 months and positive from mid-2009 on: 2008 clients converted **less** than the 2009 model expects for their profile, 2010 clients **more**.

**Interpretation.** At least half of the time trend is not explained by the observed client/campaign features. That remaining "period effect" is exactly what the macro indicators can pick up — but it also contains every other change that happened month by month (campaign strategy, scripts, offer rate, call volume, selection of whom to call using information not in the file). The macro indicators cannot be credited with it.

---

## 3. Period level: one point per macro snapshot

`reports/tables/economic_interpretation_period_assoc.csv` — Spearman ρ across the 24 year-months with ≥ 100 calls (95% bootstrap CI over periods). "Period effect" = observed vs mix-expected log-odds gap (§2, reference 2009). "Within year" = values demeaned inside each year.

| Indicator | ρ with yes-rate (CI) | ρ with period effect (CI) | Within year: ρ with yes-rate (p) | Within year: ρ with period effect (p) |
|---|---|---|---|---|
| euribor3m | **−0.84** (−0.94, −0.63) | −0.72 (−0.93, −0.35) | −0.51 (0.010) | −0.26 (0.21) |
| nr.employed | **−0.81** (−0.91, −0.55) | −0.59 (−0.85, −0.15) | −0.09 (0.67) | +0.05 (0.82) |
| emp.var.rate | −0.35 (−0.69, +0.13) | −0.47 (−0.74, −0.02) | −0.62 (0.001) | −0.36 (0.09) |
| cons.price.idx | +0.14 (−0.23, +0.48) | −0.03 (−0.36, +0.30) | −0.43 (0.04) | −0.14 (0.50) |
| cons.conf.idx | +0.19 (−0.16, +0.48) | +0.13 (−0.28, +0.49) | +0.45 (0.03) | +0.23 (0.28) |
| *calendar placebo (month counter)* | ***+0.83*** (+0.58, +0.94) | *+0.59* (+0.15, +0.86) | *+0.02 (0.91)* | *−0.17 (0.42)* |

What this shows:
1. **The calendar is as good as the economy.** Across periods, `euribor3m` (−0.84) and a meaningless month counter (+0.83) are equally strongly related to the yes-rate. With 24 points the two cannot be told apart.
2. **Within a year, once the client mix is removed, nothing is left.** Some indicators correlate with the *raw* monthly yes-rate inside a year (e.g. `emp.var.rate` −0.62), but after removing the client mix none is significantly related to the period effect (all p ≥ 0.08, even before correcting for testing 5 indicators). In 2009 falling rates coincided with a change in *who* was called.
3. The honest sample size for macro questions is **≈ 24–26 periods, not 41,188 rows**. Row-level tests (DA-09 §4) give p < 1e-10 for the same indicators — that precision is an artefact of counting every client as an independent economic observation.
4. With only 24 points, "not significant" means **no evidence**, not evidence of no effect.

---

## 4. What changed together with the economy (confounders)

`reports/tables/economic_interpretation_mix.csv` — % of calls in each year:

| Group | 2008 | 2009 | 2010 |
|---|---:|---:|---:|
| contact = cellular | 50.5 | 91.8 | 81.1 |
| poutcome = success | 0.1 | 6.0 | 31.5 |
| contacted before (`previous > 0`) | 2.7 | 32.1 | 59.0 |
| age 60+ | 0.6 | 5.9 | 16.8 |
| age < 25 | 1.4 | 4.5 | 7.6 |
| job = retired or student | 3.6 | 9.8 | 23.5 |
| job = blue-collar | 23.4 | 23.1 | 6.6 |
| default = unknown | 25.9 | 12.0 | 2.1 |
| campaign ≥ 4 contacts | 20.9 | 14.2 | 10.3 |
| **yes-rate** | **4.8** | **19.5** | **52.1** |
| calls | 27,690 | 11,440 | 2,058 |

While interest rates and employment fell, the bank also **called 13× fewer people**, switched to mobile phones, and concentrated on previous successes, retirees and students — all groups that convert better in every year (DA-09). Each of these changes is a confounder for any "economy → subscription" reading.

Full list of confounders for the macro–subscription link:

| Confounder | Evidence | Can the data separate it? |
|---|---|---|
| Calendar time / period | η² = 1.00 (DA-06); month counter ≈ `euribor3m` (§3); calendar placebo reproduces most of the model gain (DA-10) | No |
| Client mix (who was called) | §2, §4; year-adjusted segments (DA-07, DA-09) | Partly (observed features only) |
| Campaign strategy and call volume | 27,690 → 2,058 calls/year, fewer repeat attempts, more cellular | No (not recorded) |
| Repeat contacts of the same clients | `previous > 0` rises from 2.7% to 59%; no client ID | No |
| Seasonality (`month`) | Months missing in some years (no Jan/Feb, no 2008-09); `month` is itself a period marker (DA-05) | No |
| Day of the call | `euribor3m` has ≈ 14 daily values per month and works as a day stamp in tree models (DA-10 §4) | No |
| Publication lag of indicators | Quarterly indicators are released with delay (DA-03, DA-06 E6) | No (no timestamps) |

---

## 5. Research questions — evidence-based answers

Research questions from `docs/project_charter.md` §8 (four questions: RQ1–RQ2 analysis, RQ3–RQ4 modeling), answered from the economic-factor angle.

**RQ1 — Which client and campaign features are associated with subscription, and do the associations hold after adjusting for the year?**
After adjusting for year (DA-09): `poutcome = success` (+15.4 pp), age 60+ (+6.9 pp), retired (+5.9 pp), students (+5.3 pp), age < 25 (+4.2 pp), cellular (+4.1 pp), university degree (+2.5 pp); lower for ≥ 6 contacts (−4.7 pp), `default = unknown` (−3.9 pp), blue-collar (−3.7 pp), `poutcome = failure` (−3.1 pp). *Economic angle:* raw differences are 2–4× larger because the favourable groups were called mostly in the high-rate period (§4). "Contacted before" almost disappears (+0.5 pp).
*Method (statistical tests with effect size):* Yes for most client/campaign groups, with smaller effects after year adjustment; `housing`, `loan`, `age` (as a monotone variable) and "contacted before" do not hold up or become negligible (DA-09). For macro indicators, row-level tests are **not valid** (p < 1e-10 from 26 snapshots); at period level the evidence is limited to 24 points (§3).

**RQ2 — How do macro indicators relate to subscription, and can their effect be separated from time?**
Strongly related (row-level r ≈ −0.3; period-level ρ ≈ −0.8 for `euribor3m`, `nr.employed`), lower rates and lower employment going with more `yes`. **Not separable from time:** the indicators are fully determined by the month (η² = 1.00), a month counter is equally predictive (§3), inside a year the mix-adjusted link is not significant (§3), and in models a calendar placebo reproduces 80–86% of the macro gain on the test set (92–106% on validation), and the rest comes from `euribor3m` acting as a day stamp (DA-10). Answer: **associated, but not identifiable as an economic effect** with this dataset.

**RQ3 — How much does `duration` inflate model quality?**
Validation AP 0.452 → 0.663 (+0.21) and ROC-AUC 0.793 → 0.949 when `duration` is added (`with_macro/…/duration_leakage.md`). *Economic angle:* same principle as for macro — information that is not really available (or not causal) at decision time can make a model look much better than it will be in use.

**RQ4 — Which model family and imbalance strategy give the best ranking with pre-call features only, and how stable is this under random vs time-aware validation?**
*Best model.* On the stratified random test, the best model without macro is HistGradientBoosting (AP 0.448, ROC-AUC 0.784, precision@200 58.5%); the selected model with macro is XGBoost (AP 0.486, precision@200 57.5%) — `modeling_results.md`. *Economic angle (DA-10):* the macro gain in AP is real on the random split but does not improve the fixed-capacity call list and disappears out of time, so the macro-free model is the safer primary choice for pre-call ranking.
*Stability.* Not stable. Random-split results are optimistic because train and test share the same months. Out of time: DA-06 time hold-out PR-AUC 0.498 (base) vs 0.509 (+macro); DE-06 ROC-AUC 0.640 (no macro) vs 0.485 (macro) on the next period; the earlier chronological modeling protocol reached test AP 0.556 at a 48.9% positive rate (lift@200 1.16, README "Historical results"); DA-10: in the next-period windows the macro group changes AP by −0.09 to +0.01 and can push a model below random (LogReg 60→80%: AP 0.189 → 0.099, ROC-AUC 0.640 → 0.484).

**Supporting points (no longer separate research questions)**

*Target imbalance over time (dataset description).* 11.27% positive overall, but the rate is not stable: 4.8% (2008) → 19.5% (2009) → 52.1% (2010); among months with ≥ 100 calls it ranges from 3.1% (2008-05) to 57.5% (2010-05). Cellular vs telephone and `poutcome` differences hold inside every year but are smaller than the raw numbers suggest (DA-09: cellular MH OR 1.66, `poutcome = success` 5.62). *Economic angle:* the "imbalance" is itself a property of the period; a model trained on one period inherits that period's base rate.

*Attractive segments (business recommendations).* Previous successes (n = 1,373, 65.1% raw / ≈ 25% year-adjusted), age 60+ (n = 1,193), retirees (n = 1,720), students (n = 875), cellular contacts (n = 26,144) — all hold after year adjustment (DA-07, DA-09). *Economic angle:* the economy changes the **level** of every segment's rate (all segments were higher in 2009–2010), but these segments stay above the base inside each year; for most of them the size of the advantage varies by year (DA-09, Breslow–Day).

---

## 6. Limitations

- **Observational data.** Nothing here identifies a causal effect of the economy, of a channel or of a client group.
- **Year/month are reconstructed from row order** (`src/analysis/time_utils.py`); if the file order were not chronological, the decomposition would be wrong.
- **The mix model sees only recorded features.** Unrecorded targeting (e.g. lists bought, branch campaigns) stays inside the "period effect"; the share explained by mix is a lower bound for "who was called" and depends on the reference year (§2).
- **24–26 periods.** Period-level correlations have wide CIs; small months (2008-10: 67 calls, 2008-12: 10, 2010-11: 128) are excluded or unstable.
- **No out-of-range economy.** All indicator values belong to 2008–2010; the data say nothing about other rate regimes.
- **12 exact duplicate rows** are kept here for consistency with DA-01…DA-07; they do not change any number at the shown precision. The modeling split (DA-10) drops them, as in the team pipeline.

---

## 7. Recommendations

| # | Recommendation | For |
|---|---|---|
| I1 | Describe the macro group in the final report as **"campaign-period context"**, not as economic drivers; do not write "low interest rates make clients subscribe". | DA-11, DA-13, DA-14 |
| I2 | Keep the **macro-free model as the primary pre-call ranking model**; if the macro model is presented, show it next to the macro-free one with the out-of-time results (DA-10). | ML (Damir), DA-11 |
| I3 | When SHAP shows `nr.employed` / `euribor3m` on top (`model_explainability.md`), explain it as the model recognising **the period**, and show the within-month view from DA-10. | DA-11 |
| I4 | Use the indicators, if at all, for **when / how much** to campaign (expected overall conversion of a campaign wave), not for **whom** to call — all clients scored on the same day share the same values. | DA-12 |
| I5 | Any business claim about segments should use **year-adjusted** numbers (DA-07, DA-09). | DA-12, DA-13 |
