# DA-07 — Customer Segments and Outreach Patterns

**Sprint:** 3 · **Workstream:** DA · **Task:** DA-07 (issue #14)
**Dataset:** UCI Bank Marketing, `bank-additional-full.csv` (41,188 rows; base `yes` rate 11.27%)
**Reproduce:** `python -m src.analysis.customer_segments --data data/raw/bank-additional-full.csv`
**Outputs:** `reports/tables/customer_segments.csv` (all one-way and two-way segments), `reports/tables/outreach_by_contact.csv`, `reports/figures/customer_segments/*.png`
**Tests:** `pytest tests/test_customer_segments.py`

> **Read this first.** The `yes` rate rose from 4.8% (2008) to 19.5% (2009) and 52.1% (2010), and different segments were called in different years (DA-02, DA-06). A segment called mostly in 2009–2010 will look "good" even if it converts no better than others *inside the same year*. Every one-way segment therefore has two rates:
> - **raw rate** — what happened in the file;
> - **year-adjusted rate** — the rate the segment would have if its calls had the same 2008/2009/2010 mix as the whole file (direct standardisation). This removes the year-mix effect, not all confounding.
>
> All results are associations. Nothing here shows that calling a segment *causes* subscriptions.

---

## 1. Method

| Item | Rule |
|---|---|
| Sample size | Every rate is shown with `n`. Segments with **n < 100** are flagged `small`; segments with any year cell < 30 are flagged `year_adj_unstable`. |
| Uncertainty | 95% **Wilson** interval (works for small n and extreme rates). |
| Ranking | Only segments with **n ≥ 500**; `month`/`year` excluded (period markers, DA-06). |
| Lift | segment rate / 11.27%. |
| Derived groups | `age_band` (<25, 25–29, 30–39, 40–49, 50–59, 60+), `campaign_band` (1, 2, 3, 4–5, 6–10, 11+), `previous_band` (0, 1, 2, 3+), `contacted_before` (`previous > 0`), `default_status` (unknown vs known), `year` (from row order, `src/analysis/time_utils.py`). |

![Top and bottom segments](../figures/customer_segments/top_bottom_segments.png)

Orange diamonds = year-adjusted rate. For many "top" segments the diamond sits far to the left of the bar: much of their raw advantage comes from *when* they were called.

---

## 2. Key segments — raw vs year-adjusted

| Segment | n | Raw rate | Year-adjusted | Holds up after adjustment? |
|---|---:|---:|---:|---|
| `poutcome = success` | 1,373 | 65.1% | **25.4%** (lift 2.25) | ✅ Yes — strongest segment either way |
| `age 60+` | 1,193 | 39.6% | 17.6% (1.56) | ✅ Yes, but less than half the raw lift |
| `job = retired` | 1,720 | 25.2% | 16.8% (1.49) | ✅ Yes, weaker |
| `job = student` | 875 | 31.4% | 16.4% (1.46) | ✅ Yes, weaker |
| `age < 25` | 1,068 | 24.0% | 14.9% (1.32) | ✅ Yes, weaker |
| `education = university.degree` | 12,168 | 13.7% | 13.0% (1.15) | ✅ Small, stable |
| `contact = cellular` | 26,144 | 14.7% | 12.3% (1.09) | ✅ Small (vs telephone 8.1%) |
| `contacted_before = yes` | 5,625 | 26.6% | **11.2%** (0.99) | ❌ **No** — same as never contacted (10.7%) |
| `previous = 1` | 4,561 | 21.2% | 10.5% (0.93) | ❌ No |
| `poutcome = failure` | 4,252 | 14.2% | **7.6%** (0.68) | ❌ **Reverses** — below base |
| `default = unknown` | 8,597 | 5.2% | 7.9% (0.70) | ✅ Still low, less extreme |
| `job = blue-collar` | 9,254 | 6.9% | 8.4% (0.75) | ✅ Still low |
| `age 40–49` | 10,526 | 7.9% | 9.8% (0.87) | ⚠️ Slightly low |
| `campaign 6–10` | 2,516 | 6.3% | 7.3% (0.65) | ✅ Still low |
| `campaign 11+` | 869 | 3.1% | 3.6% (0.32) | ✅ Still low (2010 cell tiny → unstable flag) |
| `housing`, `loan`, `day_of_week` (all levels) | — | 10–12% | 9.5–12.3% | — no meaningful difference |

Full table (70 one-way and 84 two-way segments, with CIs) in `reports/tables/customer_segments.csv`.

---

## 3. Customer segments

### 3.1 Life stage: young and old clients

| Age band | n | Raw | Year-adjusted | % of the band's calls made in 2009–2010 |
|---|---:|---:|---:|---:|
| <25 | 1,068 | 24.0% | 14.9% | 63% |
| 25–29 | 4,601 | 14.5% | 12.1% | — |
| 30–39 | 16,938 | 10.1% | 10.5% | 32% |
| 40–49 | 10,526 | 7.9% | 9.8% | 25% |
| 50–59 | 6,862 | 10.2% | 12.2% | — |
| 60+ | 1,193 | 39.6% | 17.6% | **86%** |

- The U-shape from DA-04 is real but **much flatter** after adjustment: 60+ clients were called mostly in the high-conversion years. Inside 2008 alone the U-shape almost disappears (60+: 5.8% vs 30–39: 5.2%); it is clear in 2009 (39.1% vs 16.2%).
- `job = student` (median age 25) and `job = retired` (median age 59) carry the same life-stage signal — they overlap with `age_band`.

### 3.2 Occupation, education, marital status

- **Lowest-converting large groups:** `blue-collar` (8.4% adj., n = 9,254), `services` (8.8%, n = 3,969), `basic.9y` education (8.9%, n = 6,045).
- **Slightly above base:** `admin.` (12.3%), `university.degree` (13.0%), `single` (12.0%).
- `marital` differences mostly vanish after adjustment (10.8–12.0%).
- `default = unknown` stays below base (7.9% adj. vs 11.8% for known): clients with unknown credit status convert less in this file.

---

## 4. Outreach patterns

### 4.1 Channel

![Age × contact](../figures/customer_segments/age_band_x_contact.png)

- `cellular` beats `telephone` **in every age band** (e.g. 30–39: 12.9% vs 5.1%; 60+: 43.9% vs 19.9%, n = 216) and **in every year** (2008: 5.7% vs 3.9%; 2009: 19.9% vs 14.6%; 2010: 57.7% vs 28.4%).
- Year-adjusted gap is smaller (12.3% vs 8.1%) because cellular calls were concentrated in 2009–2010 (92% of 2009 calls were cellular vs 50% in 2008).
- Not causal: the bank may have chosen mobile contact for different clients.

### 4.2 Number of contacts in the campaign — diminishing returns

![Outreach by contact](../figures/customer_segments/outreach_by_contact.png)

| Contacts (`campaign`) | Clients | Yes-rate | Cumulative share of all `yes` | Approx. calls per `yes` |
|---|---:|---:|---:|---:|
| 1 | 17,642 | 13.0% | 49.6% | 7.7 |
| 2 | 10,570 | 11.5% | 75.7% | 17.5 |
| 3 | 5,341 | 10.7% | 88.0% | 27.9 |
| 4 | 2,651 | 9.4% | 93.4% | 42.6 |
| 5 | 1,599 | 7.5% | 96.0% | 66.6 |
| 6–9 | 2,291 | 4.2–7.7% | 99.2% | 78–188 |
| 10+ | 1,094 | 3.6% | 100% | ≥ 280 |

- Half of all subscribers said yes on a campaign that ended at the **first** contact; **88%** by the third.
- Yield keeps falling with more contacts, and the decline **survives year adjustment** (1 contact 11.9% → 6–10 contacts 7.3% → 11+ 3.6%). Heavy repeat calling was mostly a 2008 practice (94% of the 11+ group), and it rarely paid off.
- "Calls per yes" is approximate: it counts *k* calls for each client whose campaign ended at contact *k*.
- Caveat: `campaign` is the number of contacts **so far including the last one**, so clients who said yes early stop being called. Low rates at high counts partly reflect that selection — this is not proof that the 6th call "causes" refusals.

### 4.3 Previous campaigns — success matters, not contact itself

![poutcome × contact](../figures/customer_segments/poutcome_x_contact.png)
![campaign × contacted_before](../figures/customer_segments/campaign_x_contacted_before.png)

`yes` rate by year:

| `poutcome` | 2008 | 2009 | 2010 | Raw (all years) | Year-adjusted |
|---|---:|---:|---:|---:|---:|
| nonexistent | 4.9% (n = 26,956) | 18.7% (n = 7,764) | 44.8% (n = 843) | 8.8% | 10.7% |
| failure | **3.4%** (n = 699) | **12.9%** (n = 2,986) | **34.6%** (n = 567) | 14.2% | **7.6%** |
| success | 8.6% (n = 35, small) | 56.8% (n = 690) | 77.0% (n = 648) | 65.1% | 25.4% |

- **Simpson's paradox:** overall, `failure` (14.2%) looks better than `nonexistent` (8.8%), but **inside every year it is worse**. The raw ordering appears only because 84% of `failure` clients were called in 2009–2010, while 76% of never-contacted clients were called in 2008.
- So "has been contacted before" is **not** a positive signal on its own (11.2% vs 10.7% year-adjusted). What matters is the *outcome*: previous `success` stays strongly positive; previous `failure` is negative.
- Among previously contacted clients, the timing of the last contact (`pdays`) barely matters: 65.2% (0–3 days), 66.1% (4–6), 60.3% (7–10), 56.9% (11–27).
- Combination: previously contacted clients on their 1st–3rd contact convert at 26–29% (n = 569–2,851); this drops to 11.3% at 6–10 contacts (n = 203). Raw rates — these cells are mostly 2009–2010.

---

## 5. Small groups — do not over-interpret

| Group | n | Raw rate | Why not to rely on it |
|---|---:|---:|---|
| `education = illiterate` | 18 | 22.2% | CI 9.0–45.2%; no year-adjusted rate possible |
| `marital = unknown` | 80 | 15.0% | CI 8.8–24.4% |
| `default = yes` | 3 | 0% | CI 0–56% |
| `previous = 3+` | 310 | 58.7% | No 2008 rows at all; no year-adjusted rate |
| `contacted_before = yes × campaign 11+` | 9 | 0% | Too few |
| `job × year` cells for 2010 (e.g. entrepreneur 26, self-employed 53, housemaid 55) | < 100 | 42–56% | Flagged `small` |
| `month = dec / mar / sep / oct` | 182–718 | 44–51% | Period markers (DA-06); several have no 2008 calls |

---

## 6. What this suggests for targeting and modelling (non-causal)

1. **Previous success is the clearest pre-call signal** (2.25× base even after year adjustment). Prior *failure* is a negative signal; "contacted before" alone is not useful — encode `poutcome`, not just `previous > 0`.
2. **Life stage matters moderately:** 60+, retired, students and under-25s convert 1.3–1.6× base after adjustment. Expect `age`, `job` and `marital` to share this signal.
3. **Channel:** cellular is consistently higher than telephone within years and age bands, but the gap is smaller than the raw numbers suggest.
4. **Outreach intensity:** most subscriptions come from the first 2–3 contacts; beyond ~5 contacts the yield per call is very low. A capped `campaign` feature (DA-04 N3) should capture this.
5. **Always check segment findings within year** (or with a time-based split). Raw segment rates in this file mix customer differences with a 10× change in the overall conversion rate.

---

## 7. Limitations

- Year-adjustment removes the year *mix* only; other confounders (e.g. which clients the bank chose to call, campaign strategy, month within year) remain.
- The year is derived from row order (DA-02/DA-06); it relies on the file being in date order.
- Two-way tables are raw (not year-adjusted) and shown mainly for patterns; check `n` before quoting a cell.
- Includes the 12 exact duplicate rows (cleaning decision with Aisana); they do not change any figure here at the shown precision.
- The raw CSV is not committed (`data/raw/` is in `.gitignore`).
