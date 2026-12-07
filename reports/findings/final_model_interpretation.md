# DA-11 — Interpretation of the Final Model Results

**Sprint:** 5 · **Workstream:** DA · **Task:** DA-11 (issue #30)
**Frozen model:** XGBoost / initial, macro features on — selection `735bc3e296964271a42d9ee000f4556c` (`modeling_results.md`)
**Reference model:** HistGradientBoosting / initial without macro — selection `66bdec5838fd4395b372f365b1c3b673` (same 3,300 test rows)
**Reproduce:** `python -m src.analysis.final_model_interpretation --data data/raw/bank-additional-full.csv` (≈ 5 s; reads the frozen outputs, retrains nothing)
**Outputs:** `reports/tables/final_model_gains.csv`, `reports/tables/final_model_value_scenarios.csv`, `reports/tables/final_model_error_profile.csv`, `reports/tables/final_model_calibration.csv`, `reports/figures/final_model_interpretation.png`
**Tests:** `pytest tests/test_final_model_interpretation.py`

> **Short answer.** On held-out historical contacts the model works as a **ranking tool**: the top 10% of its list converts at **54%** instead of the 11.3% base rate (lift 4.8) and contains **48%** of all subscribers. At the frozen threshold it would call **15%** of the list and find **62%** of subscribers, with about **2.1 calls per subscription instead of 8.9**. The cost of that: about half of the calls are still "no", and **4 of 10 subscribers are missed**. Most of the missed subscribers are 2008 contacts: the model mainly learned *which period* converts well, and inside a period its ranking is much weaker (DA-10). These numbers describe the historical 2008–2010 mixture and are **not a forecast** for a new campaign.

---

## 1. Consistency with the frozen evaluation

The script recomputes every headline number from `reports/tables/with_macro/final_test_predictions.csv` and stops with an error if anything differs from `reports/tables/with_macro/final_test_metrics.csv` (same check for the reference model). All values match:

| Metric (test, 3,300 contacts, 372 subscribers = 11.27%) | Frozen XGBoost with macro | Reference HistGB without macro |
|---|---:|---:|
| Average Precision (random = 0.113) | **0.4864** | 0.4481 |
| ROC-AUC | 0.8158 | 0.7842 |
| Threshold (frozen on validation F1) | 0.1814 | 0.1558 |
| Precision / recall at threshold | 0.477 / 0.618 | 0.444 / 0.524 |
| Subscribers in the top 200 (random ≈ 22.5) | **115** | 117 |
| Precision@200 / Lift@200 | 57.5% / 5.10 | 58.5% / 5.19 |

Nothing in this document changes the model, the threshold or the test set. No result here is causal.

---

## 2. What the threshold decision means per 1,000 contacts

Confusion matrix of the frozen model at threshold 0.1814 (`final_test_metrics.csv`): TP 230, FP 252, FN 142, TN 2,676. Rescaled to 1,000 contacts on the list:

| | Model at frozen threshold | Calling everyone |
|---|---:|---:|
| Calls made | **146** | 1,000 |
| Subscriptions found | **70** | 113 |
| Wasted calls ("no" answers) | 76 | 887 |
| Missed subscribers (not called) | **43** | 0 |
| Contacts correctly skipped | 811 | 0 |
| Calls per subscription | **2.1** | 8.9 |

In business words:
- **False positive = a wasted call** (agent time, client annoyance). About **one in two** calls the model recommends ends in "no" (precision 47.7%).
- **False negative = a missed subscriber.** The model skips **38%** of the people who would have subscribed (recall 61.8%).
- **The threshold is a business lever, not a model property.** It was chosen to maximise F1 on validation, i.e. it weighs a wasted call and a missed subscriber equally. If a subscription is worth much more than a call, the bank should call more of the list (§4).

---

## 3. Ranking: how much of the list to call

![Gains, trade-off and errors by year](../figures/final_model_interpretation.png)

`reports/tables/final_model_gains.csv` — call the top share of the scored list:

| Policy | Calls | Subscriptions | Hit rate (precision) | Share of all subscribers found | Lift | Calls per subscription |
|---|---:|---:|---:|---:|---:|---:|
| Top 5% | 165 | 96 | 58.2% | 25.8% | 5.16 | 1.72 |
| **Top 200 (campaign capacity)** | 200 | **115** | **57.5%** | 30.9% | 5.10 | 1.74 |
| Top 10% | 330 | 179 | 54.2% | 48.1% | 4.81 | 1.84 |
| Frozen threshold (14.6%) | 482 | 230 | 47.7% | 61.8% | 4.23 | 2.10 |
| Top 20% | 660 | 249 | 37.7% | 66.9% | 3.35 | 2.65 |
| Top 30% | 990 | 277 | 28.0% | 74.5% | 2.48 | 3.57 |
| Top 50% | 1,650 | 314 | 19.0% | 84.4% | 1.69 | 5.25 |
| Everyone | 3,300 | 372 | 11.3% | 100% | 1.00 | 8.87 |

- **Diminishing returns are steep.** The first 10% of the list holds almost half of the subscribers; the next 10% adds only 70 more (hit rate 21%), and the bottom half of the list holds 16% of subscribers at a 3.5% hit rate (`final_model_calibration.csv`).
- **The success criterion of the charter is met:** lift in the top 10–20% is 3.3–4.8 (charter §9 asks for lift > 1).
- **Scores are reasonably calibrated on this test sample:** in every score decile the mean score is within ±4 pp of the observed rate (top decile: mean score 0.51 vs 54% observed). So, *for the historical mixture*, a score of 0.3 can be read as "about 30% chance". This calibration is tied to the 2008–2010 base rates (§5) and must be re-checked on a new campaign.

---

## 4. Trade-off in money terms (scenarios)

No costs or revenues were supplied, so value is expressed in **call-cost units** (same convention as `business_simulation.md`): net value = subscriptions × *V* − calls, where *V* = value of one subscription divided by the cost of one call. `reports/tables/final_model_value_scenarios.csv`:

| *V* (subscription value / call cost) | Best policy in the table | Net units | Random calling, same number of calls |
|---:|---|---:|---:|
| 1 | none breaks even — do not call | — | — |
| 2 | Top 200 | +30 | −155 |
| 5 | Top 20% | +585 | −288 |
| 10 | Top 20% | +1,830 | +84 |
| 20 | Top 50% | +4,630 | +2,070 |

- **Break-even value** of a policy = its calls per subscription: 1.7 (top 200) · 2.1 (frozen threshold) · 2.7 (top 20%) · 8.9 (call everyone). With random calling a subscription must be worth almost **9 calls** to pay off; with the model's top list **under 2 calls** is enough.
- **Simple stopping rule:** keep calling down the list while the hit rate of the next block is at least 1 / *V*. With *V* = 5 (≥ 20% needed) stop after the top 20%; with *V* = 20 (≥ 5% needed) the top half still pays.
- These are scenarios for ranking **historical records**. They ignore the incremental effect of a call (some clients might subscribe anyway), repeat contacts and capacity limits by day.

---

## 5. Where the model is right and where it fails

`reports/tables/final_model_error_profile.csv` (frozen threshold; segments as in DA-07/DA-09).

### 5.1 By derived year — the model mostly recognises the period

| Year | Test contacts | Subscription rate | Share called by the model | Precision | Recall | Share of all wasted calls | Share of all missed subscribers |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2008 | 2,242 (68%) | 4.4% | **0.4%** | 78% (7 of 9) | **7%** | 1% | **65%** |
| 2009 | 920 (28%) | 22.3% | 37.6% | 45% | 76% | **75%** | 35% |
| 2010 | 138 (4%) | 49.3% | **92%** | 53% | 99% | 24% | 1% |

- The model practically **switches off 2008** and **calls almost everybody from 2010**. Its decision is driven first by *when* the contact happened (macro values, `month`, `contact` mix — SHAP top features are `nr.employed`, `emp.var.rate`, `contact_telephone`, `euribor3m`; `model_explainability.md`).
- 92 of the 142 missed subscribers are 2008 clients: in a low-conversion period the model does not find the few buyers.
- This matches DA-10: inside one month the model ranks clients with ROC-AUC ≈ 0.57–0.60, against 0.82 on the pooled test. **For a real campaign, where every client shares the same date, expect ranking quality closer to the within-month level.** The temporal report shows the same: AP 0.14 in 2008 (base 4.4%), 0.51 in 2009, 0.75 in 2010 (`temporal_robustness.md`).

### 5.2 By client segment

| Segment (test n) | Rate | Called | Precision | Recall | Reading |
|---|---:|---:|---:|---:|---|
| `poutcome = success` (108) | 63% | 94% | **67%** | **100%** | Best-handled group; no subscriber missed |
| age 60+ (92, small) | 47% | 84% | 56% | 100% | Matches the DA-07/DA-09 segment |
| retired / student (206) | 26% | 53% | 45% | 92% | Found, but with many wasted calls |
| `poutcome = failure` (347) | 17% | 29% | 42% | 73% | Year-adjusted this group is *below* base (DA-09) — its calls are period-driven |
| `contact = telephone` (1,232) | 5.1% | 4.8% | 41% | **38%** | Mostly skipped; 28% of all missed subscribers |
| `job = blue-collar` (717) | 5.9% | 2.9% | 43% | **21%** | Mostly skipped |
| `default = unknown` (692) | 3.9% | 2.0% | 36% | 19% | Mostly skipped |
| campaign ≥ 6 contacts (257) | 5.1% | 3.5% | 22% | 15% | Low value either way |

The model reproduces the year-adjusted segment findings of DA-07/DA-09 (previous success, older clients, students/retirees up; telephone, blue-collar, unknown default, many contacts down). Low-rate groups are skipped almost entirely, which is reasonable for a capacity-limited campaign but means **a subscriber from a "weak" segment is rarely reached**.

---

## 6. Frozen model vs macro-free reference

| | XGBoost with macro (frozen) | HistGB without macro |
|---|---:|---:|
| Test AP / ROC-AUC | 0.486 / 0.816 | 0.448 / 0.784 |
| Subscribers in top 200 | 115 | **117** |
| Subscribers in top 10% / top 20% | 179 / 249 | 171 / 220 |
| Top-200 lists: shared clients | 147 of 200 (Jaccard 0.58) | |

- At the **campaign capacity** (top 200) both models are the same (115 vs 117). The macro model is ahead further down the list (top 20%: +29 subscribers), where its advantage comes from recognising the period (DA-10: a month counter reproduces 80–86% of the macro gain).
- **Out of time the macro advantage disappears** (DA-10 §5: −0.09 to +0.01 AP). Since the bank scores a new list on one date, the macro-free model is the safer choice for pre-call ranking (DA-10 M1). If the frozen macro model is presented, it must be shown together with the reference and the out-of-time result.

---

## 7. What these results do **not** say

- **No causal claims.** A high score means "similar to clients who subscribed in 2008–2010", not "calling this client will cause a subscription". Without a control group the incremental effect of a call is unknown.
- **No forecast for a new campaign.** The test is a stratified random sample of the same months as training. Conversion in a future campaign depends on its period (4.4% → 49% across years in this test alone).
- **Post-call information is excluded.** With `duration` the AP would be 0.66 (`duration_leakage.md`), but that information exists only after the call.
- **One test sample of 3,300 rows**; segment rows with n < 100 (age 60+, age < 25) are noisy.

---

## 8. Hand-over

| # | Point | For |
|---|---|---|
| F1 | Present the model as a **ranking tool** with gains/lift (§3), not as a yes/no classifier; quote accuracy only next to the 88.7% "always no" baseline. | DA-12, DA-13, DA-14 |
| F2 | Choose the cut-off from capacity and value per call (§4), not from F1; the frozen threshold is a technical default. | DA-12 |
| F3 | State clearly that most of the model's skill is period recognition (§5.1) and that a new campaign needs a pilot / out-of-time check. | DA-12, DA-14 |
| F4 | Report the macro-free model next to the frozen one (§6). | DA-13, DA-14 |
