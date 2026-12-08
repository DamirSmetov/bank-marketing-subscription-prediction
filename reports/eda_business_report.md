# EDA and Business Analysis Report — Bank Marketing Term-Deposit Subscription

**Sprint:** 6 · **Workstream:** DA · **Task:** DA-13 (issue #41)
**Scope:** consolidates the analysis workstream DA-01 … DA-12 with the frozen modeling results. Every number below is taken from a committed findings document or table (source in brackets); this report adds no new analysis.
**Dataset:** UCI Bank Marketing, `bank-additional-full.csv` — 41,188 phone contacts of a Portuguese bank, May 2008 – November 2010, 20 inputs + target `y` (Moro, Cortez & Rita, 2014).
**Best model on the historical test:** XGBoost / initial with macro features (test AP 0.486), selection `735bc3e296964271a42d9ee000f4556c`.
**Recommended model for a new campaign:** HistGradientBoosting without macro features (test AP 0.448), selection `66bdec5838fd4395b372f365b1c3b673`. At the 200-call capacity both models are equal (117 vs 115 subscribers, lift 5.19 vs 5.10), and this model does not depend on macro indicators, which act as a calendar and lose their gain out of time (DA-08, DA-10).

---

## Executive summary

1. **The task is ranking, not classification.** Only **11.27%** of contacts subscribed; "always no" is 88.7% accurate and useless. The bank needs to know *whom to call first* (DA-02).
2. **Time dominates the data.** The subscription rate rose from **4.8% (2008)** to **19.5% (2009)** and **52.1% (2010)** while call volume fell 13×. Raw differences between groups are inflated because the "good" groups were mostly called in the later years (DA-02, DA-07).
3. **After adjusting for year, a few client signals hold:** previous campaign success (**25.4%**, 2.25× base), age 60+ / retirees / students / under-25s (1.3–1.6×), mobile contact (+4.1 pp); fewer than 6 contacts (6+ contacts −4.7 pp). "Contacted before" by itself is not a signal, and a previous **failure** is negative (DA-07, DA-09).
4. **Macro-economic indicators are period markers, not drivers.** Their 26 values are fully determined by the month; a month counter works as well as `euribor3m`; their model gain disappears out of time (DA-06, DA-08, DA-10).
5. **The best model on the historical test (XGBoost with macro) ranks well:** test AP **0.486** (random 0.113), ROC-AUC 0.816; the top 200 of 3,300 contacts contain **115** subscribers vs 22.5 at random (lift 5.1); 1.7 calls per subscription instead of 8.9 (DA-11).
6. **But most of its skill is recognising the period:** at the frozen threshold it calls 0.4% of 2008 contacts and 92% of 2010 contacts; inside one month its ranking is much weaker (ROC-AUC ≈ 0.57–0.60). The macro-free model (HistGradientBoosting) is as good at the 200-call capacity (117 subscribers) and safer for a new campaign, so it is the **recommended model** (DA-10, DA-11).
7. **Recommendation:** rank the list with the macro-free pre-call model, size the campaign by value per call, prioritise previous successes, cap contacts at ~5, and validate in a pilot with a random control group (DA-12).

---

## 1. Business context and questions

- **Decision:** before a call is made, decide which clients to call first and how many (charter §1–2).
- **Allowed information:** only what is known before the call. `duration` (call length) is **excluded** — it is known only after the call (charter §4).
- **Costs:** a wasted call costs agent time and client goodwill; a missed subscriber costs a deposit. No cost or revenue figures were supplied, so value is expressed in call-cost units.
- **Research questions:** four questions, RQ1–RQ4, listed in `docs/project_charter.md` §8. RQ1–RQ2 are about the data, RQ3–RQ4 are about the models. Answers are in §9 below.

---

## 2. Data profile and quality

Sources: DA-01 `dataset_profile.md`, DE-02 `data_quality.md`, DA-03 `docs/data_dictionary.md`.

| Item | Finding | Consequence |
|---|---|---|
| Size | 41,188 rows × 21 columns (10 numeric, 11 categorical) | — |
| Missing values | No NaN; missing coded as `unknown`: `default` 20.9%, `education` 4.2%, `housing`/`loan` 2.4% (same 990 rows), `job` 0.8%, `marital` 0.2% | Keep `unknown` as a category (it is informative for `default`) |
| `pdays` | `999` in 96.3% of rows = no day count recorded, not "never contacted" (4,110 previously contacted rows also have 999) | Use a flag `pdays_recorded`; use `poutcome`/`previous` for contact history |
| `default = yes` | Only 3 rows | Effectively a binary `unknown` vs `no` |
| Duplicates | 12 exact duplicate rows | Dropped by the team pipeline before modeling (41,176 rows) |
| `duration` | Leakage: median 449 s for `yes` vs 163.5 s for `no` | Excluded from every deployable model |
| Macro indicators | Only 10–316 distinct values; 26 monthly snapshots | Period context, not client attributes (§5) |
| Rare levels | `education = illiterate` 18, `marital = unknown` 80, `month = dec` 182 | Merge or handle with `min_frequency` |

---

## 3. Target and time

![Target distribution](figures/target_distribution.png)

Source: DA-02 `target_imbalance.md`.

| | Rows | Subscribed | Rate |
|---|---:|---:|---:|
| All | 41,188 | 4,640 | **11.27%** |
| 2008 (derived) | 27,690 | 1,339 | 4.8% |
| 2009 | 11,440 | 2,228 | 19.5% |
| 2010 | 2,058 | 1,073 | 52.1% |

- Imbalance 7.9 : 1 → evaluate with Average Precision, precision/recall at a cut-off and lift@k; report accuracy only next to the 88.7% baseline.
- The overall 11.3% is mostly a 2008 number. The year is derived from row order (`src/analysis/time_utils.py`) and is an **analysis helper, not a model feature**.

---

## 4. Feature distributions

### 4.1 Numeric features (DA-04 `numerical_eda.md`)

![Target separation](figures/numerical_distributions/target_separation.png)

| Feature | Pattern | Single-feature AUC |
|---|---|---:|
| `age` | U-shaped: < 25 → 24.0%, 30–59 → 9.5%, 60+ → 39.6% (raw); flatter after year adjustment | 0.49 |
| `campaign` | Long tail (max 56); rate falls from 13.0% at 1 contact to 3.1% at 11+ | 0.44 |
| `previous` | 86% zero; rising raw rate is mostly a year-mix effect | 0.61 |
| `pdays` | The signal is *whether* a value is recorded (63.8% vs 9.3%), not the day count | 0.49 |
| macro (5) | Few spikes, bimodal, strongest raw separation (`nr.employed` 0.25, `euribor3m` 0.26) | 0.25–0.54 |
| `duration` (leakage) | Strongest of all, but post-call | 0.82 |

### 4.2 Categorical features (DA-05 `categorical_eda.md`)

![Association overview](figures/categorical_distributions/association_overview.png)

| Feature | Cramér's V | Main pattern |
|---|---:|---|
| `poutcome` | 0.32 | success 65.1% vs nonexistent 8.8% |
| `month` | 0.27 | mar/sep/oct/dec 44–51% vs may 6.4% — a **period marker** (96% of those calls are from 2009–2010) |
| `job` | 0.15 | student 31.4%, retired 25.2% vs blue-collar 6.9% |
| `contact` | 0.14 | cellular 14.7% vs telephone 5.2% |
| `default` | 0.10 | `unknown` 5.2% vs `no` 12.9% |
| `education`, `marital`, `day_of_week` | 0.02–0.07 | small differences |
| `housing`, `loan` | ≈ 0 | no association |

---

## 5. Economic indicators

![Economic indicators over time](figures/economic_over_time.png)

Sources: DA-06 `economic_analysis.md`, DA-08 `economic_interpretation.md`, DA-10 `economic_feature_comparison.md`.

| Finding | Evidence |
|---|---|
| The five indicators are nearly one variable | `euribor3m`–`emp.var.rate` r = 0.97, `euribor3m`–`nr.employed` 0.95; VIF up to 64 |
| They are a calendar | η² by year-month = 1.00; 26 snapshots, not 41,188 observations |
| Their link with `y` is between periods | Row-level r ≈ −0.3 (strongest three); within year \|r\| ≤ 0.09 for all five |
| A month counter does as well | Period-level ρ with the yes-rate: `euribor3m` −0.84, month counter +0.83 |
| Client mix explains part of the trend | With 2009 as reference, the client mix explains ≈ 35% (2008) and ≈ 48% (2010) of the change; the rest is a period effect that mixes economy, strategy and offers |
| Model gain is time identification | Calendar placebo reproduces 80–86% of the macro AP gain; daily `euribor3m` acts as a call-day stamp |
| Out of time the gain disappears | AP change −0.09 to +0.01; LogReg 60→80%: AP 0.189 → 0.099 (below random) |

**Business reading:** the indicators tell *when* a call happened, not *whom* to call. Use them, if at all, for campaign planning (volume, timing), never to rank clients — all clients scored on one day share the same values.

---

## 6. Customer segments and outreach

![Top and bottom segments](figures/customer_segments/top_bottom_segments.png)

Sources: DA-07 `customer_segments.md`, DA-09 `statistical_analysis.md`. Year-adjusted = direct standardisation to the overall 2008/2009/2010 mix.

| Segment | n | Raw rate | Year-adjusted | Holds up? |
|---|---:|---:|---:|---|
| `poutcome = success` | 1,373 | 65.1% | **25.4%** | Yes — strongest |
| age 60+ | 1,193 | 39.6% | 17.6% | Yes |
| retired | 1,720 | 25.2% | 16.8% | Yes |
| student | 875 | 31.4% | 16.4% | Yes |
| age < 25 | 1,068 | 24.0% | 14.9% | Yes |
| cellular | 26,144 | 14.7% | 12.3% | Yes, small |
| contacted before | 5,625 | 26.6% | 11.2% | **No** (≈ never contacted 10.7%) |
| `poutcome = failure` | 4,252 | 14.2% | **7.6%** | **Reverses** (Simpson's paradox) |
| `default = unknown` | 8,597 | 5.2% | 7.9% | Yes, low |
| blue-collar | 9,254 | 6.9% | 8.4% | Yes, low |
| campaign 6–10 contacts | 2,516 | 6.3% | 7.3% | Yes, low |

**Outreach intensity:** 49.6% of subscribers said yes in a campaign that ended at the 1st contact, 88.0% by the 3rd, 96.0% by the 5th; beyond that each extra subscriber cost 78–188+ calls (DA-07 §4.2).

---

## 7. Statistical robustness

Source: DA-09 `statistical_analysis.md` (Mantel–Haenszel by year, Holm correction over 20 tests).

- **13 of 15** group contrasts remain significant after year adjustment and Holm correction, but effects are **2–4× smaller** than raw.
- Strongest: `poutcome = success` MH OR **5.62** (+15.4 pp). Others: age 60+ 2.13, retired 1.78, cellular 1.66, student 1.57, age < 25 1.55; lower for blue-collar 0.61, `default = unknown` 0.61, 6+ contacts 0.62, previous failure 0.65.
- `housing` loses significance; `loan` never shows any.
- For 12 of 15 contrasts the effect differs by year (Breslow–Day) — often strong only in 2009.
- Row-level p-values for macro indicators are **not valid** (26 independent snapshots).

---

## 8. Model results in business language

![Gains, trade-off and errors](figures/final_model_interpretation.png)

Sources: `findings/modeling_results.md`, follow-up reports under `findings/with_macro/735bc3e296964271a42d9ee000f4556c/`, DA-11 `final_model_interpretation.md`.

**Two final models, two roles.** Both were selected on validation only, with the threshold fixed on validation, and each was evaluated once on the same test set:
- **Best on the historical test — XGBoost with macro.** Highest AP and ROC-AUC on contacts from the same months as training.
- **Recommended for a new campaign — HistGradientBoosting without macro.** Equal at the 200-call capacity, and it does not rely on macro indicators, which only mark the period (DA-08, DA-10).

**Final test (3,300 held-out contacts, 372 subscribers):**

| Metric | Best on historical test: XGBoost with macro | Recommended: HistGB without macro | Random / trivial |
|---|---:|---:|---:|
| Average Precision | 0.486 | 0.448 | 0.113 |
| ROC-AUC | 0.816 | 0.784 | 0.500 |
| Subscribers in top 200 | 115 | 117 | 22.5 |
| Precision@200 / Lift@200 | 57.5% / 5.10 | 58.5% / 5.19 | 11.3% / 1.00 |
| Precision / recall at frozen threshold | 47.7% / 61.8% | 44.4% / 52.4% | — |

**Per 1,000 listed contacts** (XGBoost, at its validation threshold): 146 calls → 70 subscriptions, 76 wasted calls, 43 subscribers missed; **2.1 calls per subscription vs 8.9** when calling everyone.

**Gains:** top 10% of the list → 54% hit rate and 48% of all subscribers; top 20% → 67% of subscribers; the bottom half holds only 16% of subscribers.

**Value scenarios** (subscription value *V* in call costs): best policy is the top 200 at *V* = 2 (+30 units vs −155 random), the top 20% at *V* = 5–10, the top half at *V* = 20; below *V* ≈ 2 no list pays.

**Where it fails:** 65% of missed subscribers are 2008 contacts (model recall in 2008: 7%); 75% of wasted calls are 2009 contacts; telephone, blue-collar and unknown-default clients are mostly skipped (recall 19–38%).

**Other checks:** train–validation AP gap +0.108 (`overfitting.md`); adding `duration` would raise validation AP 0.452 → 0.663, which shows how much post-call information inflates quality (`duration_leakage.md`); AP by year 0.14 / 0.51 / 0.75 at base rates 4.4% / 22.3% / 49.3% (`temporal_robustness.md`); within-month ROC-AUC ≈ 0.57–0.60 (DA-10).

---

## 9. Answers to the research questions

The charter (§8) sets four research questions. Each answer below states the result, the evidence, and the source document.

**RQ1. Which client and campaign features are associated with subscription, and do the associations hold after adjusting for the year?**

*Answer:* yes for most of them, but the effects are 2–4 times smaller than the raw numbers.
- Higher subscription after year adjustment: previous campaign success (25.4% year-adjusted, 2.25× the base rate), age 60+ and under 25, retirees and students (1.3–1.6×), cellular contact (+4.1 pp), university degree.
- Lower: blue-collar, `default = unknown`, 6+ contacts in the campaign (−4.7 pp), previous campaign failure.
- No practical effect: `housing`, `loan`, and "contacted before" on its own.
- *Method:* chi-square with Cramér's V, Mantel–Haenszel adjustment for year, Holm correction; 13 of 15 contrasts hold (§6, §7; DA-07, DA-09).

**RQ2. How do macro-economic indicators relate to subscription, and can their effect be separated from time?**

*Answer:* they are strongly related, but they cannot be separated from time in this dataset.
- The five indicators take only 26 values, and the month fully determines them (η² = 1.00); they correlate with each other up to r = 0.97.
- A plain month counter predicts the monthly subscription rate as well as `euribor3m` (ρ = +0.83 vs −0.84). Inside a year, the link is not significant.
- In models, a calendar placebo gives 80–86% of the macro gain, and on a later period the gain is −0.09 to +0.01 AP.
- *Conclusion:* treat the indicators as period markers, not as drivers (§5; DA-06, DA-08, DA-10).

**RQ3. How much does `duration` inflate model quality?**

*Answer:* a lot. Adding `duration` raises validation AP from 0.452 to 0.663 (+0.21) and ROC-AUC from 0.793 to 0.949.
- `duration` is known only after the call, so this is target leakage. The feature is excluded from every deployable model and is used only in this benchmark (§8; `duration_leakage.md`).

**RQ4. Which model family and imbalance strategy rank clients best with pre-call features, and how stable is the result under random vs time-aware validation?**

*Answer (model):* gradient boosting with class weights.
- Five models were compared against a dummy baseline (validation AP 0.113): Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting and XGBoost.
- On the stratified random test: XGBoost with macro reached AP 0.486 and ROC-AUC 0.816; HistGradientBoosting without macro reached AP 0.448 and ROC-AUC 0.784. At the 200-call capacity both are equal: 115 vs 117 subscribers in the top 200 (lift ≈ 5.1).

*Answer (stability):* not stable over time.
- Random-split results are optimistic, because train and test share the same months.
- The earlier chronological protocol reached only lift@200 1.16. Out of time, the macro gain disappears, and a model with macro features can fall below random (Logistic Regression: ROC-AUC 0.484).
- Within one month, ranking quality is modest (ROC-AUC ≈ 0.57–0.60).
- *Final choice:* XGBoost with macro is the best model on the historical test; HistGradientBoosting without macro is the **recommended model** for a new campaign, because it is equal at the 200-call capacity and does not depend on the period. It must still be checked on a new period (§8, §11; `modeling_results.md`, DA-10, DA-11).

**Topics from the first draft of the questions** are answered in other sections:
- target imbalance over time → §3;
- statistical tests with effect sizes → method for RQ1–RQ2, §7;
- attractive segments (previous successes n = 1,373, retirees 1,720, age 60+ 1,193, students 875) → recommendations, §10.

---

## 10. Business recommendations

Full version with value, constraints and risks: `findings/business_recommendations.md` (DA-12).

| # | Recommendation | Priority |
|---|---|---|
| R1 | Rank the call list with the macro-free pre-call model and call in score order | High |
| R2 | Size the campaign by value per call: keep calling while the next block's hit rate ≥ 1 / *V* | High |
| R3 | Always include previous-campaign successes | High |
| R4 | Cap contacts at ~5 per client per campaign | High |
| R5 | Moderate priority for age 60+, retirees, students, under-25s (with suitability checks) | Medium |
| R6 | Prefer mobile contact — test it in the pilot | Medium |
| R7 | Do not prioritise "contacted before" or previous failures | Medium |
| R8 | Use macro indicators only for planning when / how much to call | Medium |
| R9 | Pilot with a random control group; monitor hit rate and calibration monthly | High before roll-out |
| R10 | Add client ID, call date, costs/revenue and consent flags to the data | Medium |

---

## 11. Limitations

- **Observational data** — every finding is an association; the incremental effect of a call is unknown.
- **Time:** year/month are reconstructed from row order; the test is a random sample of the same months as training, so it does not measure performance on a future campaign.
- **Model skill is largely period recognition**; inside one month, ranking quality is modest.
- **No client ID** — repeat contacts of the same client cannot be identified.
- **No cost/revenue data** — value analysis uses scenarios.
- **Small groups and months** (e.g. 2008-12 with 10 calls, age 60+ with 92 test rows) give unstable rates.
- **Only 2008–2010** — the data say nothing about other economic regimes.

---

## 12. Reproduce and artifact index

Run from the repository root with the raw CSV in `data/raw/` (SHA-256 in `configs/modeling.yaml`); commands are listed in the README.

| Topic | Findings | Main command |
|---|---|---|
| Profile, imbalance, dictionary | `findings/dataset_profile.md`, `findings/target_imbalance.md`, `../docs/data_dictionary.md` | `python -m src.analysis.dataset_profiling`, `python -m src.analysis.target_distribution` |
| Distributions | `findings/numerical_eda.md`, `findings/categorical_eda.md` | `python -m src.analysis.numerical_eda`, `python -m src.analysis.categorical_eda` |
| Economic indicators | `findings/economic_analysis.md`, `findings/economic_interpretation.md`, `findings/economic_feature_comparison.md` | `python -m src.analysis.economic_analysis`, `…economic_interpretation`, `…economic_feature_comparison` |
| Segments and tests | `findings/customer_segments.md`, `findings/statistical_analysis.md` | `python -m src.analysis.customer_segments`, `…statistical_analysis` |
| Modeling | `findings/modeling_results.md`, `findings/with_macro/735bc3e296964271a42d9ee000f4556c/` | `python -m src.modeling.final_evaluation test` and follow-up stages |
| Model interpretation | `findings/final_model_interpretation.md` | `python -m src.analysis.final_model_interpretation` |
| Recommendations | `findings/business_recommendations.md` | — |
| Slides | `presentation_business.md` / `presentation_business.pdf` | see DA-14 |

Tests: `pytest` (synthetic data only; `tests/test_business_reports.py` checks that the key numbers in this report, DA-12 and the slides match the frozen tables).
