# DA-10 — Models With and Without Economic Features

**Sprint:** 4 · **Workstream:** DA · **Task:** DA-10 (issue #26)
**Dataset:** UCI Bank Marketing, `bank-additional-full.csv` — after the team pipeline: 12 duplicates dropped, `duration` excluded → 41,176 rows
**Reproduce:** `python -m src.analysis.economic_feature_comparison` (≈ 1 min; needs the raw CSV with the SHA-256 in `configs/modeling.yaml`)
**Outputs:** `reports/tables/economic_feature_comparison.csv`, `…_bootstrap.csv`, `…_within_period.csv`, `…_lists.csv`, `reports/figures/economic_feature_comparison.png`
**Tests:** `pytest tests/test_economic_feature_comparison.py`
**Uses (unchanged):** `src/modeling/split.py` (stratified split), `src/modeling/models.py` (initial model settings, `build_model_pipeline`), `src/preprocessing/pipeline.py` (`features.use_macro`)

> **Short answer.** On the team's stratified random split the macro group adds **+0.04 to +0.06 Average Precision** for all three model families (paired bootstrap CIs exclude 0). But (1) a **calendar placebo** — the same five columns filled with a month counter — reproduces **80–86%** of that gain, and replacing daily `euribor3m` by its monthly value removes most of the rest; (2) **inside a month** macro does not help to rank clients beyond that day stamp; (3) at a fixed capacity of 200 calls the list finds −5 to +5 more subscribers; (4) **out of time** the gain disappears (−0.09 to +0.01 AP) and can turn into a large loss (LogReg: AP 0.19 → 0.10). **Business reading:** macro tells the model *when* a call happened, not *whom* to call. Use the macro-free model for pre-call ranking.

---

## 1. Set-up: what is aligned

| Item | Value |
|---|---|
| Variants | `without macro` (`features.use_macro: false`) vs `with macro` (`true`). Diagnostics on the random split: `calendar placebo` (the 5 macro columns replaced by the month counter 0 = 2008-05 …) and `with macro, monthly euribor` (daily `euribor3m` replaced by its month median) |
| Models | Logistic Regression, HistGradientBoosting, XGBoost — the **initial** settings from `src/modeling/models.py` (no tuning, so no variant gets extra tuning budget) |
| Random split | Team split from `load_modeling_split()`: train 30,421 / validation 7,455 / test 3,300 (stratified, seed 42) |
| Time splits | Same cleaned rows in date order: **60→80%** (train first 60% = May–Nov 2008, test next 20% = rest of 2008 and Mar–May 2009) and **80→100%** (train first 80%, test last 20% = from May 2009) |
| Alignment | For every comparison both variants use the **same rows**, the same preprocessing and the same estimator settings; only `use_macro` changes |
| Business metrics | Average Precision (AP), ROC-AUC, precision and lift in the **top 10%** of the list, and for the random test the **top 200** (campaign capacity in `business_simulation.md`) |

Consistency check: on the random validation set this script reproduces `reports/experiments/initial_models.csv` (e.g. HistGB 0.4082 / 0.4480, LogReg 0.4239 with macro, XGBoost 0.4058 without macro). XGBoost with macro gives 0.4489 vs 0.4520 there — a library-version difference (scikit-learn 1.9.1 here, 1.7.1 in the stored run), not a different set-up.

---

## 2. Random split: macro adds ranking quality

![AP with vs without macro](../figures/economic_feature_comparison.png)

**Random test (3,300 contacts, 11.3% positive):**

| Model | Variant | AP | ROC-AUC | Precision top 10% | Lift top 10% | Hits in top 200 |
|---|---|---:|---:|---:|---:|---:|
| LogReg | without macro | 0.410 | 0.768 | 46.7% | 4.14 | 112 (56.0%) |
| LogReg | with macro | 0.453 | 0.803 | 51.2% | 4.54 | 112 (56.0%) |
| LogReg | calendar placebo | 0.447 | 0.797 | 48.5% | 4.30 | 111 (55.5%) |
| LogReg | with macro, monthly euribor | 0.454 | 0.803 | 51.5% | 4.57 | 115 (57.5%) |
| HistGB | without macro | 0.448 | 0.784 | 51.8% | 4.60 | 117 (58.5%) |
| HistGB | with macro | **0.508** | **0.824** | 53.9% | 4.78 | 122 (61.0%) |
| HistGB | calendar placebo | 0.496 | 0.812 | 52.4% | 4.65 | 119 (59.5%) |
| HistGB | with macro, monthly euribor | 0.495 | 0.815 | 52.4% | 4.65 | 118 (59.0%) |
| XGBoost | without macro | 0.443 | 0.782 | 51.5% | 4.57 | 118 (59.0%) |
| XGBoost | with macro | 0.491 | 0.817 | 53.9% | 4.78 | 113 (56.5%) |
| XGBoost | calendar placebo | 0.484 | 0.804 | 52.7% | 4.68 | 118 (59.0%) |
| XGBoost | with macro, monthly euribor | 0.484 | 0.806 | 53.6% | 4.76 | 119 (59.5%) |

Random selection would find 22.5 subscribers in 200 calls. The validation set (7,455 rows, `economic_feature_comparison.csv`) shows the same pattern.

**Paired bootstrap (2,000 resamples of the test rows), with − without macro:**

| Model | Δ AP (95% CI) | Δ precision in top 10%, pp (95% CI) |
|---|---|---|
| LogReg | +0.044 (+0.016, +0.073) | +4.6 (−0.6, +8.5) |
| HistGB | +0.060 (+0.034, +0.087) | +2.1 (−1.5, +5.8) |
| XGBoost | +0.048 (+0.024, +0.072) | +2.4 (−1.5, +5.4) |

The AP gain is statistically clear for every model. The gain where the business acts — the top of the list — is small and **not distinguishable from zero**; in the top 200 it is +5 (HistGB), 0 (LogReg) and −5 (XGBoost) subscribers.

---

## 3. Where the gain comes from: the calendar

| Model | AP gain from macro (test) | Calendar placebo gets | Monthly-euribor macro gets |
|---|---:|---:|---:|
| LogReg | +0.044 | 86% of it | 101% |
| HistGB | +0.060 | 80% | 79% |
| XGBoost | +0.048 | 84% | 85% |

(validation: placebo 106% / 92% / 99%)

- A **month counter with no economic meaning** gives the models almost the whole macro gain. Under a random split, train and test contain the same months, so knowing the month = knowing that month's yes-rate (4.8% in 2008 vs 52% in 2010; DA-02, DA-08).
- The last 15–20% for the tree models comes from **daily `euribor3m`**: it takes ≈ 14 different values per month, so trees can recognise *call days* (campaign waves). With `euribor3m` set to its monthly median, the trees fall back to the placebo level.
- So the whole AP gain is explained by **time identification** (month + day). This is consistent with SHAP ranking `nr.employed`, `emp.var.rate`, `euribor3m` at the top (`model_explainability.md`) and with DA-08 (macro values = calendar).

---

## 4. Does macro help to choose *whom* to call?

On a real campaign day every client on the list has **the same macro values**, so macro can only change the order of clients through interactions. The right test is ranking quality **inside** a period. Pooled random hold-out (validation + test, 10,755 rows, 24 months with both classes and ≥ 30 rows), `economic_feature_comparison_within_period.csv`:

| Model | Variant | ROC-AUC pooled | ROC-AUC within year | ROC-AUC within month |
|---|---|---:|---:|---:|
| LogReg | without macro | 0.758 | 0.615 | 0.566 |
| LogReg | with macro | 0.788 | 0.633 | 0.568 |
| LogReg | calendar placebo | 0.784 | 0.626 | 0.563 |
| HistGB | without macro | 0.773 | 0.635 | 0.572 |
| HistGB | with macro | 0.803 | 0.661 | 0.599 |
| HistGB | with macro, monthly euribor | 0.797 | 0.651 | 0.576 |
| HistGB | calendar placebo | 0.796 | 0.650 | 0.569 |
| XGBoost | without macro | 0.773 | 0.630 | 0.565 |
| XGBoost | with macro | 0.800 | 0.654 | 0.594 |
| XGBoost | with macro, monthly euribor | 0.793 | 0.644 | 0.571 |
| XGBoost | calendar placebo | 0.793 | 0.643 | 0.568 |

1. **Most of every model's ROC-AUC is time.** Pooled ≈ 0.76–0.80, inside a year ≈ 0.62–0.66, inside a month only ≈ 0.57–0.60. The models are much better at telling 2008 from 2010 than at telling two clients of the same month apart.
2. **Within a month, macro adds ≈ +0.03 for tree models — and all of it disappears with monthly `euribor3m`** (0.599 → 0.576 HistGB, 0.594 → 0.571 XGBoost, vs 0.572 / 0.565 without macro). That residual is the day stamp, not economics. For LogReg macro adds nothing within a month (0.566 → 0.568).
3. **Different, not better, lists.** The top-10% list with macro shares only **51–68%** of its clients with the macro-free list (Jaccard, test). Both lists are dominated by 2009–2010 contacts (95–97% without macro, 98–100% with macro, vs 32% in the test set): even without macro the model recognises the period through `month`, `contact`, `poutcome` and `previous`.

---

## 5. Out of time: the gain does not transfer

| Window | Model | AP without → with macro | ROC-AUC without → with | Precision top 10% without → with |
|---|---|---|---|---|
| **60→80%** (test pos. rate 11.1%; train 4.8%) | LogReg | **0.189 → 0.099** | 0.640 → **0.484** | 23.4% → 5.0% |
| | HistGB | 0.100 → 0.097 | 0.487 → 0.454 | 6.2% → 8.2% |
| | XGBoost | 0.091 → 0.094 | 0.442 → 0.440 | 4.7% → 6.3% |
| **80→100%** (test pos. rate 30.8%) | LogReg | 0.500 → 0.508 | 0.703 → 0.696 | 51.8% → 63.7% |
| | HistGB | 0.455 → **0.426** | 0.667 → 0.634 | 48.1% → 48.3% |
| | XGBoost | 0.474 → **0.448** | 0.680 → 0.650 | 52.3% → 51.8% |

- **60→80%** is the hardest case: the model is trained only on May–Nov 2008 and tested across the 2009 regime change. Macro makes LogReg **worse than random** (ROC-AUC 0.48), the same result as DE-06 (`feature_engineering.md`: 0.485 vs 0.640). Trees fail with or without macro (ROC-AUC < 0.5): 2009 months and levels never appear in training.
- **80→100%**: macro costs the trees −0.03 AP and does not help LogReg's AP (+0.008, ROC-AUC −0.007). LogReg's top 10% improves (+12 pp), but this depends on rates continuing to fall in the same direction as in training (linear extrapolation); the same model lost 18 pp in the 60→80% window.
- Overall, out of time macro changes AP by **−0.09 to +0.01** — no reliable gain, with a risk of a large loss when the economy changes direction.

---

## 6. Incremental value and limitations — summary

| Question | Answer |
|---|---|
| Does macro improve the model on the team's random test? | **Yes in AP/ROC-AUC** (+0.04…+0.06 AP, CI > 0); **not clearly at the top of the list** (top 10% CI includes 0; top 200: −5…+5 hits). |
| Is that gain economic information? | **No evidence.** A month counter reproduces 80–86%; monthly `euribor3m` removes the day-level rest. |
| Does it help to rank clients on the same day? | **No** beyond the day stamp (within-month ROC-AUC unchanged once `euribor3m` is monthly). |
| Does it hold for a future campaign? | **No**: −0.09 to +0.01 AP out of time; can turn a working model into a worse-than-random one. |
| What is macro useful for, then? | Possibly for **campaign planning** (expected conversion of a whole wave, how many calls to make) — but even that is a period effect mixed with strategy changes (DA-08). |

Limitations:
- Initial (untuned) settings; tuned models (`modeling_results.md`) may move the numbers by ≈ 0.01–0.04 AP, not the conclusions. The HistGB/no-macro test result (AP 0.4481, 117 hits in top 200) equals the team's final no-macro model exactly.
- One random test set of 3,300 rows (bootstrap CIs shown); two time windows, each a single cut.
- Time windows contain months never seen in training (no Jan/Feb; 2008-09 missing) — unknown `month` levels go to the encoder's `infrequent` bucket.
- Year/month reconstructed from row order; the calendar placebo and monthly euribor use this reconstruction.
- Observational data: these comparisons say what the features *do in a model*, not what the economy does to clients.

---

## 7. Recommendations

| # | Recommendation | For |
|---|---|---|
| M1 | Use the **macro-free model as the primary pre-call ranking model** (HistGB without macro: test AP 0.448, precision@200 58.5%, lift@200 5.19). The macro model is not better at the top of the list. | ML (Damir), DA-11 |
| M2 | If the macro model stays as the frozen model (`final_model.use_macro: true`), report it **together with** the macro-free result and the out-of-time table (§5), and describe macro as "period context". | ML, DA-11, DA-13 |
| M3 | In explainability slides, show the **within-month** view (§4): the model's ability to rank clients of the same day is ≈ 0.57–0.60 ROC-AUC, not 0.80. | DA-11, DA-14 |
| M4 | For any claim about future campaigns, use a **time-ordered** evaluation; random-split metrics describe the historical mixture only (as the README already notes). | ML, DA-11 |
| M5 | Do not use daily `euribor3m` as a model feature without aggregating it to the month: its day-level variation acts as a call-date identifier. | DE (Aisana), ML |
