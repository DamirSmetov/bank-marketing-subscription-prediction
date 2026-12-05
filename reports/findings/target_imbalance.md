# DA-02 — Target Class Imbalance (`y`)

**Sprint:** 1 · **Workstream:** DA · **Task:** DA-02
**Dataset:** UCI Bank Marketing, `bank-additional-full.csv` (41,188 rows × 21 columns)
**Reproduce:** `python -m src.analysis.target_distribution --data data/raw/bank-additional-full.csv`
**Outputs:** `reports/figures/target_distribution.png`, `reports/findings/target_distribution.json`

---

## 1. Counts and proportions

| Class | Meaning | Count | Share |
|---|---|---:|---:|
| `no`  | Client did **not** subscribe to a term deposit | 36,548 | 88.73% |
| `yes` | Client **subscribed** to a term deposit (positive class) | 4,640 | 11.27% |
| **Total** | | **41,188** | **100%** |

- **Imbalance ratio:** 7.88 negatives for every positive (≈ 8 : 1).
- **Majority-class baseline:** a model that always predicts `no` reaches **88.73% accuracy** while finding zero subscribers.
- **Base conversion rate:** if the bank calls a random client from this list, the chance of a sale is **11.27%**. This is the bar every model and every targeting rule must beat.
- No missing values in `y`; only the two labels `yes`/`no` appear (the script fails loudly if that ever changes).

![Target distribution](../figures/target_distribution.png)

This is a **moderate** imbalance: not extreme like fraud (< 1%), but strong enough that default metrics and default thresholds will mislead us.

### 1.1 The imbalance is not stable over time

The file has no year column, but rows are in date order (May 2008 → Nov 2010). Following Kataev (2020), the year can be recovered from row ranges (the month sequence jumps from `dec` back to `mar` at each boundary):

| Year (derived) | Rows | Share of data | `yes` | `yes` rate |
|---|---:|---:|---:|---:|
| 2008 (rows 0–27,689) | 27,690 | 67.2% | 1,339 | **4.8%** |
| 2009 (rows 27,690–39,129) | 11,440 | 27.8% | 2,228 | **19.5%** |
| 2010 (rows 39,130–41,187) | 2,058 | 5.0% | 1,073 | **52.1%** |

So the overall 11.3% is mostly a 2008 number. The positive rate grows about 10× from 2008 to 2010 while the call volume falls sharply (fewer calls during the financial crisis; the data do not show *why* conversion rose — targeting, economy and client mix all changed at once, see DA-06/DA-07). `year` is a derived helper for analysis only — it is not a feature for the model.

---

## 2. Implications for model evaluation

1. **Do not use accuracy as the main metric.** 88.7% accuracy is free (always say "no"). Any reported accuracy must be shown next to this baseline.
2. **Primary metrics should focus on the positive class:**
   - **PR-AUC (average precision).** The random baseline is 0.113 (the positive rate), not 0.5. Report it relative to that.
   - **Recall and precision for `yes`**, plus **F1** (or F-beta if the business values recall more).
   - **ROC-AUC** is fine as a secondary metric, but it can look high on imbalanced data even when precision is poor.
   - **Business metrics:** precision@k / lift@k (e.g. "conversion rate in the top 10% / 20% of scored clients").
3. **Always use stratified splits.** Use `train_test_split(..., stratify=y)` and `StratifiedKFold` so each fold keeps about 11.3% positives. The test set is never resampled.
4. **Tune the decision threshold.** The default 0.5 cut-off will predict too few `yes`. Choose the threshold on validation data based on call capacity or on the cost of a call vs. the value of a sale.
5. **Handling imbalance (to test in modelling, not here):** `class_weight="balanced"` / `scale_pos_weight ≈ 7.9`, or resampling (SMOTE, under-sampling) **inside the training fold only**. With 4,640 positives we have enough minority examples, so class weights plus threshold tuning are usually enough.
6. **Report a confusion matrix** at the chosen threshold, so false positives (wasted calls) and false negatives (missed customers) are visible.
7. **Random split vs. time split.** Because the `yes` rate drifts from 4.8% to 52.1% (section 1.1), a random stratified split mixes years and gives an optimistic, unrealistic picture. As an extra check, also evaluate on a time-ordered hold-out (e.g. train on the earlier rows, test on the last ~10–20%) and report both. Expect precision and the PR-AUC baseline to differ a lot between the two.
8. **Watch for leakage that inflates the positive class signal.** `duration` (call length) is strongly linked to `y`: median duration is 449 s for `yes` vs 163.5 s for `no`, and in the top 20% of durations 33% of calls are `yes` vs 0.5% in the bottom 20%. But duration is only known **after** the call. Models for pre-call targeting must exclude it (see `docs/data_dictionary.md`). A model with `duration` will look much better than any model we can actually deploy.

---

## 3. Implications for business prioritization

- **The real task is ranking, not yes/no classification.** The call center has limited capacity. The model's job is to order clients so the most likely buyers are called first. This is why precision@k and lift matter more than accuracy.
- **Two error types have different costs:**
  - *False positive* = one wasted call (agent time, client annoyance, possible opt-out).
  - *False negative* = a lost deposit (revenue).
  A sale is usually worth much more than a call, so the bank will generally accept lower precision to get higher recall — the exact trade-off should be agreed with the business owner and used to set the threshold.
- **Lift tells the business story.** Example from the raw data (descriptive, not a model): clients whose previous campaign outcome was `success` subscribed at **65.1%**, which is **5.8× the 11.27% base rate** (raw; after adjusting for the year mix it is 25.4%, ≈ 2.25× — still the strongest segment, DA-07). A good model should find groups like this automatically and show the lift in the top deciles.
- **Expected-value view for planning:**
  `expected sales from N calls = N × precision at that threshold`.
  With random calling, 1,000 calls ≈ 113 sales. Any model should be judged by how many more sales it produces for the same 1,000 calls.
- **Segment-level reporting.** Because positives are rare, small segments (e.g. months like `dec` with 182 calls) can have very noisy conversion rates. Show counts next to rates and avoid decisions based on tiny groups.

---

## 4. Recommendations for the modelling workstream

| # | Recommendation |
|---|---|
| R1 | Stratified 80/20 split + 5-fold `StratifiedKFold`; fix `random_state`. |
| R2 | Primary metric: PR-AUC; secondary: ROC-AUC, recall/precision/F1 for `yes`, lift@10% and @20%. |
| R3 | Always report the majority baseline (88.73% accuracy, 0.113 PR-AUC) in the same table. |
| R4 | Exclude `duration` from deployable models; optionally keep one "benchmark" model with it, clearly labelled. |
| R5 | Try `class_weight="balanced"` first; resampling only inside CV folds. |
| R6 | Pick the final threshold from a capacity/cost rule agreed with the business, not 0.5. |
| R7 | Add a time-ordered hold-out next to the random split, because the `yes` rate changes strongly by year. |

---

## 5. Notes and limitations

- Numbers are from `bank-additional-full.csv` (May 2008 – Nov 2010). The smaller `bank-full.csv` (45,211 rows) has a similar split (≈ 11.7% `yes`); re-run the script if the team uses that file.
- 12 rows are exact duplicates; they are kept here (they do not change the percentages at 2-decimal precision) and are handled in data cleaning.
- The raw CSV is not committed (`data/raw/` is in `.gitignore`).
- Reference: A. Kataev, *UCI Bank Marketing Dataset, Part 1: EDA* (Medium) — source of the row-range year split; the yearly figures above were recomputed by us.
