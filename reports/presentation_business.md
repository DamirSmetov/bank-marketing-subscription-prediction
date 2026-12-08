---
marp: true
size: 16:9
paginate: true
title: Bank Marketing — Who to Call First
style: |
  section { font-family: "Inter", "Helvetica Neue", Arial, sans-serif; font-size: 24px; color: #191919; padding: 48px 64px; }
  h1 { font-size: 40px; color: #191919; margin-bottom: 12px; }
  h2 { font-size: 32px; color: #257de0; margin-bottom: 10px; }
  table { font-size: 19px; border-collapse: collapse; }
  th { background: #f2f5fa; }
  td, th { padding: 4px 10px; }
  strong { color: #191919; }
  .small { font-size: 16px; color: #666666; }
  .take { background: #eef5fd; border-left: 6px solid #257de0; padding: 8px 16px; margin-top: 12px; }
  section.lead h1 { font-size: 52px; }
  section.lead { justify-content: center; }
  img { display: block; margin: 0 auto; }
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Bank Marketing: Who to Call First

Term-deposit subscription — data insights, economic analysis, model results and recommendations

<span class="small">DA workstream · Sprint 6 · DA-14 · Data: UCI Bank Marketing, 41,188 phone contacts, May 2008 – Nov 2010</span>

---

## Business context

- A Portuguese bank sells **term deposits by phone**. Every call costs agent time; most calls end in "no".
- **Decision:** *before* the call — whom to call first, and how many to call.
- **Allowed information:** only what is known before the call. Call **duration** is excluded: it is known only after the call (it would lift validation AP from 0.45 to 0.66 on paper).
- **Success criterion:** the top of the ranked list converts clearly above the base rate (lift > 1).

<div class="take">The task is <b>ranking</b>, not yes/no classification.</div>

---

## The data in one slide

| Item | Finding | What we did |
|---|---|---|
| Size | 41,188 rows, 20 inputs + target | — |
| Missing | No NaN; `unknown` category (`default` 21%) | Kept `unknown` as a category |
| `pdays = 999` | 96% of rows; means "no day count", not "never contacted" | Flag + `poutcome` |
| Duplicates | 12 rows | Dropped before modeling |
| Macro indicators | Only 26 monthly snapshots | Treated as a separate group |
| Leakage | `duration` | Excluded from every deployable model |

<span class="small">Sources: DA-01, DE-02, DA-03</span>

---

## Only 11% subscribe — and the rate changes 10× over time

![w:520](figures/target_distribution.png)

| | 2008 | 2009 | 2010 | All |
|---|---:|---:|---:|---:|
| Calls | 27,690 | 11,440 | 2,058 | 41,188 |
| Subscription rate | **4.8%** | **19.5%** | **52.1%** | 11.27% |

<div class="take">"Always no" is 88.7% accurate. Groups called mostly in 2009–2010 look better than they are.</div>

---

## Which clients subscribe more — after removing the year effect

| Segment | n | Raw rate | **Year-adjusted** | Verdict |
|---|---:|---:|---:|---|
| Previous campaign = success | 1,373 | 65.1% | **25.4%** (2.25×) | Strongest |
| Age 60+ / retired / student | 875–1,720 | 25–40% | 16–18% | Holds, smaller |
| Mobile contact | 26,144 | 14.7% | 12.3% | Holds, small |
| Contacted before | 5,625 | 26.6% | 11.2% | **No effect** |
| Previous campaign = failure | 4,252 | 14.2% | **7.6%** | **Reverses** |
| Blue-collar / default unknown | 8,597–9,254 | 5–7% | 8% | Low |

<span class="small">13 of 15 contrasts survive Mantel–Haenszel year adjustment + Holm correction, but effects are 2–4× smaller than raw (DA-07, DA-09). Associations, not causes.</span>

---

## More calls to the same client rarely pay off

![w:700](figures/customer_segments/outreach_by_contact.png)

- **50%** of subscribers said yes in a campaign that ended at the 1st contact, **88%** by the 3rd, **96%** by the 5th.
- 6+ contacts: **−4.7 pp** after year adjustment; each extra subscriber costs 78–188+ calls.

---

## Economic indicators = a calendar, not a driver

![w:620](figures/economic_over_time.png)

- 5 indicators, 26 values, **fully determined by the month** (η² = 1.00); r up to 0.97 with each other.
- A plain **month counter** predicts the monthly rate as well as `euribor3m` (ρ +0.83 vs −0.84).
- In models, a calendar placebo gives **80–86%** of the macro gain; out of time the gain is **−0.09 to +0.01 AP**.

<div class="take">Macro tells the model <b>when</b> a call happened, not <b>whom</b> to call.</div>

---

## Two final models: best on history vs recommended

| Test: 3,300 held-out contacts | XGBoost + macro<br>**best on history** | HistGB, no macro<br>**recommended** | Random |
|---|---:|---:|---:|
| Average Precision | **0.486** | 0.448 | 0.113 |
| ROC-AUC | 0.816 | 0.784 | 0.500 |
| Subscribers in top 200 | 115 | **117** | 22.5 |
| Lift@200 | 5.1 | 5.2 | 1.0 |

- XGBoost: top 10% of the list → 54% hit rate, **48%** of all subscribers; 1.7 calls per subscription (top 200) vs 8.9 at random.

<div class="take">Equal at 200 calls, and HistGB does not depend on macro indicators (a calendar that fails out of time) → <b>recommended for a new campaign</b>.</div>

<span class="small">Both selected on validation, each tested once. XGBoost 735bc3e2…, HistGB 66bdec58… (DA-10, DA-11).</span>

---

## Trade-off: hit rate vs coverage

![w:1100](figures/final_model_interpretation.png)

Per 1,000 contacts at the frozen threshold: **146 calls → 70 subscriptions**, 76 wasted calls, **43 subscribers missed**.

---

## How many to call depends on the value of a subscription

*V* = value of one subscription in call costs (no bank figures supplied → scenarios)

| *V* | Best policy | Net value (call-cost units) | Random calling |
|---:|---|---:|---:|
| 1 | Do not call | — | — |
| 2 | Top 200 | +30 | −155 |
| 5–10 | Top 20% | +585 … +1,830 | −288 … +84 |
| 20 | Top 50% | +4,630 | +2,070 |

<div class="take">Rule: keep calling while the next block's hit rate ≥ 1 / <i>V</i>.</div>

---

## Where the model fails

| Derived year | Rate | Called by model | Recall | Share of missed subscribers |
|---|---:|---:|---:|---:|
| 2008 | 4.4% | **0.4%** | 7% | **65%** |
| 2009 | 22.3% | 38% | 76% | 35% |
| 2010 | 49.3% | **92%** | 99% | 1% |

- The model mostly recognises the **period**; inside one month its ranking is modest (ROC-AUC ≈ 0.57–0.60).
- Mostly skipped: telephone, blue-collar, unknown-default clients (recall 19–38%).

<div class="take">Historical lift will not fully carry over to a new campaign → pilot first.</div>

---

## Recommendations

| # | Action | Value | Priority |
|---|---|---|---|
| R1 | Rank the list with the **macro-free** pre-call model | ~5× hit rate vs random (historical) | High |
| R2 | Size the campaign by value per call (1 / *V* rule) | Break-even 1.7–2.7 vs 8.9 call costs | High |
| R3 | Always include previous successes | 25% year-adjusted rate | High |
| R4 | Cap at ~5 contacts per client | Frees capacity; 96% of yes by 5th call | High |
| R5–R7 | Moderate priority 60+/retired/students; test mobile first; ignore "contacted before" | 1.3–1.6× | Medium |
| R8 | Macro only for planning *when / how much* | Avoids out-of-time loss | Medium |
| R9 | **Pilot with a random control group**, monitor monthly | Measures real effect | High |

---

## Limitations

- **Observational data:** associations only; the effect of making a call is unknown.
- **Time:** year/month reconstructed from row order; the test mixes the same months as training → no forecast for a new campaign.
- **Period recognition:** much of the model's skill; within-month ranking is weaker.
- **Missing data:** no client ID, call date, costs/revenue, consent flags.
- **Small groups / months** give unstable rates; data cover only 2008–2010.

---

<!-- _class: lead -->

# Next steps

1. Agree *V* (value per subscription in call costs) with finance
2. Deploy scoring with the macro-free model for one pilot wave + 10% random control
3. Monitor hit rate and calibration monthly; retrain on new campaigns
4. Add client ID, call date and cost data to the campaign records

<span class="small">Full details: reports/eda_business_report.md · findings/final_model_interpretation.md · findings/business_recommendations.md</span>
