# DA-12 — Business Recommendations for Term-Deposit Campaigns

**Sprint:** 5 · **Workstream:** DA · **Task:** DA-12 (issue #31)
**Based on:** validated results only — final model interpretation (DA-11, `final_model_interpretation.md`), frozen test and follow-up reports (`modeling_results.md`, `with_macro/735bc3e296964271a42d9ee000f4556c/*.md`), year-adjusted segments and tests (DA-07 `customer_segments.md`, DA-09 `statistical_analysis.md`), macro analysis (DA-06/DA-08/DA-10).
**Reproduce the numbers:** every figure below comes from a committed table; the source is given in each row. No new model or test was run for this document.

> **Short answer.** (1) Rank the call list with the pre-call model and call from the top — on historical contacts this finds about **5× more subscribers per call** than random calling. (2) Size the campaign by **value per call**, not by a fixed threshold. (3) Give priority to **previous successes**, and moderately to **older clients, retirees and students**; (4) **stop after about 5 contacts**; (5) use macro indicators only to plan **when and how much** to call, never **whom**. (6) Before roll-out, run a **pilot with a random control group**, because the data cannot show the effect of a call and the model's skill is largely period recognition.

All recommendations rest on **associations** in 2008–2010 data. None of them is proven to *cause* more subscriptions; R9 is how the bank can find out.

---

## 1. Recommendations at a glance

| # | Recommendation | Expected value (historical evidence) | Effort | Priority |
|---|---|---|---|---|
| R1 | Score every client before the campaign and call in score order | Top 200 of 3,300: 115 subscribers vs 22.5 random (lift 5.1); 1.7 vs 8.9 calls per subscription | Medium (scoring step in the campaign tool) | **High** |
| R2 | Set campaign size by value per call (stopping rule) | Break-even value falls from 8.9 to 1.7–2.7 call costs | Low (one finance input) | **High** |
| R3 | Always include previous-campaign successes | 25.4% year-adjusted rate (2.25× base); model recall in this group 100% | Low | **High** |
| R4 | Cap contacts at ~5 per client per campaign | 6+ contacts: −4.7 pp (year-adjusted); 96% of subscribers said yes by the 5th contact | Low (rule in dialer) | **High** |
| R5 | Moderate priority for age 60+, retirees, students, under-25s | Year-adjusted 1.3–1.6× base | Low | Medium |
| R6 | Prefer mobile contact where a number exists — as a tested hypothesis | +4.1 pp year-adjusted (MH OR 1.66) | Low | Medium |
| R7 | Do not prioritise "contacted before" or previous failures | Contacted before: +0.5 pp after year adjustment; previous failure: −3.1 pp | None | Medium |
| R8 | Use macro indicators for campaign planning only | No evidence of value for choosing clients; can hurt out of time | None | Medium |
| R9 | Pilot with a random control group and monitor | Measures the real (incremental) effect; recalibrates the model | Medium | **High (before roll-out)** |
| R10 | Fix data gaps (client ID, call date, costs, consent) | Makes R1–R9 measurable | Medium | Medium |

---

## 2. Recommendations in detail

### R1 — Rank the call list with the pre-call model

- **What:** before each campaign wave, score all eligible clients with the pre-call model (no `duration`) and give agents the list in descending score order.
- **Value:** on 3,300 held-out historical contacts, the top 200 contained **115** subscribers vs **22.5** expected at random (precision 57.5%, lift 5.10, `business_simulation.md`); the top 10% held **48%** of all subscribers (DA-11 §3). Calls per subscription: **1.7** (top 200) vs **8.9** (random).
- **Which model:** the **macro-free HistGradientBoosting** model (DA-10 M1). At the 200-call capacity it is as good as the frozen macro model (117 vs 115 subscribers), and it does not depend on economic indicators that act as a calendar and fail out of time (DA-10 §5). Keep the frozen macro model as a reported comparison.
- **Constraints:** uses only fields available before the call (client data, previous-campaign outcome, contact channel, contact count so far). `month`/`day_of_week` of the planned call must be known when scoring.
- **Risks:** the historical lift will **not** fully transfer — inside a single month the model's ranking is much weaker (ROC-AUC ≈ 0.57–0.60 vs 0.82 pooled; DA-10 §4, DA-11 §5.1). Expect a smaller lift in a real campaign until R9 measures it.

### R2 — Size the campaign by value per call, not by a fixed threshold

- **What:** agree with finance the value of one subscription expressed in call costs (*V*). Call down the ranked list while the expected hit rate of the next block is at least **1 / *V***.
- **Value (historical scenarios, DA-11 §4):**

| *V* | Policy | Net value (call-cost units, per 3,300 contacts) | Random calling |
|---:|---|---:|---:|
| 2 | Top 200 | +30 | −155 |
| 5 | Top 20% | +585 | −288 |
| 10 | Top 20% | +1,830 | +84 |
| 20 | Top 50% | +4,630 | +2,070 |

  If a subscription is worth less than ~2 calls, no list pays; with random calling it must be worth ~9 calls.
- **Constraints:** daily agent capacity; the frozen threshold (0.18, F1-optimal) treats a wasted call and a missed subscriber as equal, which is rarely true for the bank.
- **Risks:** the scores are calibrated to the 2008–2010 mix; the hit rate per block must be re-estimated in the pilot (R9) before using the rule with real money.

### R3 — Always include clients with a previous success

- **What:** put every client whose last campaign ended in `success` on the list, with a tailored script (they already know the product).
- **Value:** 65.1% raw, **25.4% year-adjusted** (2.25× base) — the strongest and most stable signal in every analysis (DA-07 §2; DA-09 MH OR 5.6, +15.4 pp). In the test the model already called 94% of this group with 67% precision and missed none (DA-11 §5.2).
- **Constraints:** small pool — 1,373 clients (3.3% of all contacts); it only grows if outcomes of every campaign are recorded.
- **Risks:** the size of the advantage differs by year (8.6% in 2008 vs 77% in 2010, DA-07 §4.3); do not plan volumes from the raw 65%.

### R4 — Stop after about five contacts per client in a campaign

- **What:** cap repeat calls at 5 per client per campaign (dialer rule); review clients at the cap instead of calling again.
- **Value:** half of all subscribers said yes in a campaign that ended at the 1st contact, 88% by the 3rd, 96% by the 5th; beyond that each extra subscriber cost **78–188+ calls** (DA-07 §4.2). The drop survives year adjustment: 6+ contacts −4.7 pp, MH OR 0.62 (DA-09). Freed capacity can go to higher-ranked new clients (R1).
- **Constraints / risks:** `campaign` counts contacts *including* the last one, so clients who say yes early stop being called — part of the drop is selection, not a "6th-call effect". Treat the cap as a capacity rule and check it in the pilot.

### R5 — Moderate priority for life-stage segments

- **What:** age 60+, retirees, students and under-25s may be ranked higher or get adapted offers.
- **Value:** year-adjusted rates 14.9–17.6% vs 11.3% base, lift 1.3–1.6 (DA-07 §2); all hold after year adjustment and Holm correction (DA-09).
- **Constraints:** these groups overlap (retirees ≈ 60+, students ≈ under 25) — do not add their effects together. Groups are small (875–1,720 clients each).
- **Risks:** the effect is strong mainly in 2009 (e.g. age 60+ OR 1.21 / 2.99 / 1.29 by year, DA-09 §3) — not a stable law. For older clients, check **product suitability and fair-treatment rules** (vulnerable customers) before targeting them more intensively.

### R6 — Prefer mobile contact where available, as a hypothesis to test

- **What:** when a client has both numbers, try the mobile number first.
- **Value:** cellular beats telephone in every year and age band; year-adjusted +4.1 pp, MH OR 1.66 (DA-09); 12.3% vs 8.1% year-adjusted (DA-07 §4.1).
- **Risks:** channel was chosen by the bank, not assigned at random — the gap may reflect *which* clients were called by mobile. Only an A/B split inside the pilot can confirm it.

### R7 — Do not treat "contacted before" or a previous failure as a positive signal

- **What:** do not give extra priority just because a client was contacted in an earlier campaign; treat a previous **failure** as a mild negative.
- **Evidence:** the raw advantage (+17.8 pp) almost disappears after year adjustment (+0.5 pp); `poutcome = failure` reverses from +5.4 pp to **−3.1 pp** and is lower than "never contacted" inside every year — a Simpson's paradox (DA-07 §4.3, DA-09 §3).
- **Value:** avoids wasting calls on a group that only *looked* good because it was called in high-conversion years.

### R8 — Use macro indicators for *when / how much*, not *whom*

- **What:** economic indicators may inform campaign planning (expected overall conversion of a wave, how many agents to schedule). They should not be used to rank clients — on any given day all clients share the same values.
- **Evidence:** the 26 macro snapshots are a calendar (η² = 1.00, DA-06); a month counter is as predictive as `euribor3m` (DA-08 §3); a calendar placebo reproduces 80–86% of their model gain and out of time they change AP by −0.09 to +0.01, in one case pushing a model below random (DA-10).
- **Risks:** even for planning, the link is a period effect mixed with strategy changes; it is not proven that "low interest rates make clients subscribe" (DA-08 I1). Indicators are published with a lag — use only values known on the planning date.

### R9 — Pilot with a random control group before roll-out, then monitor

- **What:** in the first campaign wave, keep a **random control group** (e.g. 10% of the eligible list, called in random order or not called) next to the model-ranked list. Compare subscriptions per call and per client.
- **Why:** the data cannot show the **incremental** effect of a call, the model was evaluated on a random mixture of 2008–2010 months (README: a later campaign needs an out-of-time evaluation), and most of its historical skill is period recognition (DA-11 §5.1).
- **Monitor monthly:** hit rate of the called top block vs the expected rate from the scores (calibration), overall base rate, share of each segment called, precision@capacity. Recalibrate or retrain when the expected and observed hit rates diverge.
- **Keep exploring:** reserve a small random share of calls (5–10%) in every wave so that low-scored groups are still observed; otherwise the model only learns from clients it already prefers (feedback loop).

### R10 — Close the data gaps

| Gap | Why it matters |
|---|---|
| No client ID | Repeat contacts of the same client cannot be counted or deduplicated (R4, R9) |
| No call date (only month/weekday in row order) | Time-aware validation and macro publication lag cannot be checked properly |
| No cost or revenue data | R2 uses scenarios instead of real values |
| No consent / do-not-call flag in the file | Ranking must run only on clients the bank is allowed to call |
| No record of the offered rate / script | The "period effect" (DA-08) cannot be split into economy vs offer vs strategy |

---

## 3. What not to do

- **Do not use call duration** (or any post-call field) in targeting: it is known only after the call; it would raise AP from 0.45 to 0.66 on paper (`duration_leakage.md`) and nothing in practice.
- **Do not plan from raw segment rates** (e.g. "65% of previous successes subscribe"): raw rates overstate effects by up to 4× because favourable groups were called mostly in 2009–2010 (DA-09 S1). Use year-adjusted numbers.
- **Do not judge the model by accuracy:** "always no" already scores 88.7% (DA-02).
- **Do not exclude weak segments entirely** (telephone, blue-collar, unknown default): their rates are low, but they still contain subscribers (the model reaches only 19–38% of them, DA-11 §5.2). Keep them in the exploration share (R9).
- **Do not rely on `housing`, `loan` or day of week** for targeting: no meaningful year-adjusted difference (DA-09; Monday −2.2 pp is borderline).

---

## 4. Constraints and risks — summary

| Risk | Where it comes from | Mitigation |
|---|---|---|
| Lift lower than in the test | Test months are mixed with training months; within-month ranking is weak (DA-10, DA-11) | Pilot with control group (R9); report out-of-time results |
| Base rate changes from campaign to campaign | 4.4% (2008) → 49% (2010) in the test | Size the campaign with R2 using the pilot's hit rates, not historical ones |
| Model learns the period, not the client | Macro / `month` / channel mix (DA-08, DA-10) | Macro-free model (R1), monthly monitoring |
| Causal misreading of segments | Observational data | Present segments as associations; test channel and contact cap in pilot |
| Unequal treatment of client groups | Model skips low-rate groups; older clients targeted more | Exploration share; suitability checks for older clients |
| Small groups, noisy rates | e.g. age 60+ in test n = 92 | Always show n and CI next to a rate |

---

## 5. Hand-over

- **DA-13:** the consolidated report uses §1 as its recommendations chapter.
- **DA-14:** slides "Recommendations" and "Limitations" follow §1 and §4.
- **ML (Damir):** R1 assumes the macro-free model as the deployable candidate; if the team keeps the macro model, R1's evidence still holds at capacity 200, but the out-of-time risk in §4 applies more strongly.
