# Project Charter — Bank Marketing Term-Deposit Subscription Prediction

| | |
|---|---|
| Task ID | P-01 (Sprint 0, workstream PM) |
| Status | Final (Sprint 6): research questions reduced to four, deliverables match the committed files |
| Owners | Aidana Zholdasbekova (analysis / business research), Aisana Orazkulova (data preparation), Damir Smetov (modeling, team lead) |

> Roles follow the team agreement: the analyst studies the data and explains business meaning; Aisana owns the reproducible preprocessing pipeline; Damir trains models and changes preprocessing only after agreement with Aisana.

## 1. Background and business objective

The data describe direct-marketing phone campaigns of a Portuguese bank (May 2008 – November 2010). During each campaign, call-center agents contacted clients and offered a term deposit.
Calls cost agent time, and many of them end without a subscription. The business objective is to **spend call-center effort on the clients who are most likely to subscribe**, i.e. to increase the number of subscriptions per call and reduce wasted calls and client annoyance from repeated contacts.

**Business question:** *Before calling a client, how likely is it that they will subscribe to a term deposit, and whom should we call first?*

## 2. Use case and decision point

- **Use case:** pre-call lead scoring. For each client in the contact list the model outputs the probability of subscription; the campaign manager uses it to rank and prioritise clients (or to skip those with a very low score).
- **Decision point:** the moment **before** the call is made. The model may use only information that is available at that moment.
- **Stakeholders:**
  - Campaign / marketing manager — consumes the ranking, decides how many clients to call.
  - Call-center agents and supervisors — work through the prioritised list.
  - Bank management — cares about conversion, cost per subscription and client experience.
  - Project team — analyst, data engineer, ML engineer (this course project); reviewer: team lead.

## 3. Target

- **Target variable:** `y` — whether the client subscribed to a term deposit (`yes` / `no`), encoded as 1 / 0.
- **Task type:** binary classification with a probability output.
- **Class balance (from DA-01 profiling of `bank-additional-full.csv`):** 41,188 rows, **11.27% positive** (4,640 `yes`, 36,548 `no`). The problem is imbalanced, so accuracy is not an adequate metric (see section 8).

## 4. Why `duration` is excluded from the primary model (target leakage)

`duration` is the length of the last call in seconds. It is **known only after the call has ended**, and the call ends precisely because the client has accepted or refused; very short calls are almost always refusals (for example, rows with `duration = 0` are all `no`). Using it would mean predicting the outcome with information produced by the outcome itself.

Consequences:

1. `duration` is **not used as a feature in the main pre-call model**. This holds for training, validation, and inference alike.
2. `duration` may be studied separately in EDA (e.g. how call length relates to subscription) and, if wanted, in a clearly labelled *benchmark-only* model showing how much the leaked feature would inflate the metrics. Such a model is never the project's headline result.
3. Any time-ordered or "after the call" information is treated the same way: a feature is allowed only if it is known **before** the call.

This is also the guidance given by the dataset authors and repeated in public analyses of this dataset.

## 5. Data

| Item | Description |
|---|---|
| Source | UCI Machine Learning Repository — Bank Marketing (Moro, Cortez, Rita, 2014), file `bank-additional-full.csv` |
| Size | 41,188 rows, 20 input columns + target `y` |
| Feature groups | Client (age, job, marital, education, default, housing, loan); last contact (contact, month, day_of_week, duration); campaign history (campaign, pdays, previous, poutcome); macro-economic context (emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed) |
| Raw data policy | The raw CSV stays in `data/raw/` and is **not committed** to git |

Known data-quality points (details in `reports/findings/dataset_profile.md`):

- No NaN values; missing information is encoded as `unknown` (largest share: `default`, ≈21%).
- `pdays = 999` in ≈96% of rows; it is a placeholder, not a number of days, and is not identical to "never contacted" (`poutcome` must be considered together with it).
- 12 fully duplicated rows; removed before the train/validation/test split (DE-03, Aisana; see `docs/data_pipeline.md`).
- Macro indicators take only a few distinct values (they are period snapshots shared by many clients) and are strongly correlated with each other and with time.

## 6. Scope

**In scope**

- Data profiling and EDA of the dataset, including the macro-economic context and statistical hypothesis tests.
- A reproducible preprocessing pipeline usable for both training and inference.
- Baseline and improved classification models for pre-call prediction, evaluation with imbalance-aware metrics, and interpretation of the results.
- Business recommendations (which client segments and conditions look most promising).
- Final report and presentation.

**Out of scope**

- Real-time deployment in a bank system; A/B testing of campaigns.
- Causal claims about what *caused* a client to subscribe — the data are observational.
- Using any post-call information (`duration`) in the primary model.
- Personal-data issues beyond what the public dataset already contains (the dataset is anonymised and public).

## 7. Assumptions and constraints

**Assumptions**

- The public dataset is representative enough of the campaign process to learn from.
- The variables other than `duration` are available before the call. *(Check for each feature during DA/preprocessing; `month` and `day_of_week` are known before the call, but their usefulness as general predictors is limited, see below.)*
- The macro indicators correspond to the time of contact and could be obtained at scoring time.

**Constraints and risks**

- **Imbalance:** ≈11% positives; needs stratified splits, suitable metrics, and possibly class weights or resampling (resampling only inside training folds).
- **Time dependence:** the data cover 2008–2010, a period of strong economic change (financial crisis). Macro variables mostly act as a proxy for time; a random split may be over-optimistic, so a **time-aware validation** should be considered and compared with a random split.
- **Collinearity** among macro variables; handle during feature selection, and interpret coefficients carefully.
- **Unknown values** may carry information themselves (e.g. `default = unknown`); agreed with Aisana to keep `unknown` as its own category (DE-03).
- Sprint-based student project: limited time; priority is a reproducible, well-documented pipeline rather than maximum score.

## 8. Research questions

The project answers four research questions: two about the data (analysis) and two about the models.

**Analysis**

- **RQ1.** Which client and campaign features (age, job, education, contact channel, number of contacts in the current campaign, `poutcome`, `previous`) are associated with subscription, and do these associations hold after adjusting for the year of the call?
- **RQ2.** How do macro-economic indicators relate to subscription, and can their effect be separated from the effect of time?

**Modeling**

- **RQ3.** How much does `duration` inflate model quality compared with the pre-call feature set? (benchmark only, to justify excluding it)
- **RQ4.** Which model family and imbalance strategy give the best ranking quality with pre-call features only, and how stable is this result under random vs time-aware validation?

**Where the other early questions went.** The first draft had eight questions. Three were not removed; they became part of other sections:

| Early question | Now covered in |
|---|---|
| Target imbalance and its change over time, channel and previous outcome | Dataset description: DA-02 `target_imbalance.md`; report §3 |
| Do group differences survive statistical tests with effect sizes? | Method used to answer RQ1 and RQ2: DA-09 `statistical_analysis.md`; report §7 |
| Which segments are large and attractive enough to prioritise? | Business recommendations: DA-07 `customer_segments.md`, DA-12 `business_recommendations.md`; report §10 |

## 9. Success criteria

**Business-oriented (primary)**

- The model's top-ranked clients (for example the top 10–20% by score) contain a clearly higher share of subscribers than the base rate (**lift > 1** over random calling), reported as lift / gain curves and precision at top-k.

**Technical** *(thresholds are proposals, to be confirmed by the team lead after the baseline is available)*

- Metrics reported: ROC-AUC, **PR-AUC**, recall and precision at chosen thresholds, F1 (or F-beta), plus lift@k. Accuracy is reported but is not a decision metric because of the imbalance.
- The best model beats a trivial baseline (always-`no`, and a simple logistic regression) on PR-AUC and ROC-AUC under the agreed validation scheme.
- `duration` is absent from the primary feature set (verified by a test or a check in the pipeline).
- Preprocessing is reproducible: one command/pipeline for training and inference; changes agreed between Aisana and Damir and recorded.

**Project-level**

- Every result has an artifact (code, table, figure, or document) committed through a pull request reviewed by the team lead. The project uses Python scripts (`src/`), not notebooks.
- EDA and business deliverables:
  - findings DA-01 … DA-11: `reports/findings/*.md`
  - figures: `reports/figures/`; tables: `reports/tables/`
  - business recommendations (DA-12): `reports/findings/business_recommendations.md`
  - EDA and business report (DA-13): `reports/eda_business_report.md`
  - final presentation (DA-14): `reports/presentation_business.md` and `reports/presentation_business.pdf`

## 10. Deliverables and timeline (analysis workstream)

Sprints follow the GitHub issues set by the team lead.

| Sprint | Output |
|---|---|
| Sprint 0 | Project charter, business problem and research questions (P-01) |
| Sprint 1 | Dataset profile (DA-01), target distribution and class imbalance (DA-02), data dictionary (DA-03) |
| Sprint 2 | Numerical distributions (DA-04), categorical distributions (DA-05), economic indicators and correlations (DA-06) |
| Sprint 3 | Customer segments and outreach patterns (DA-07), interpretation of economic factors and research questions (DA-08) |
| Sprint 4 | Statistical significance of selected features (DA-09), models with vs without economic features (DA-10) |
| Sprint 5 | Interpretation of final model results (DA-11), business recommendations (DA-12) |
| Sprint 6 | EDA and business analysis report (DA-13), final presentation and research slides (DA-14) |

## 11. Working agreements

- Each participant works in a personal branch and opens a pull request into `main`; the team lead reviews and merges.
- Raw data and secrets are never committed.
- File paths and interfaces between roles are agreed with the relevant teammate before changing them.

## 12. References

- Moro, S., Cortez, P., Rita, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support Systems, 62, 22–31.
- UCI Machine Learning Repository — Bank Marketing dataset.
- Kataev, A. *UCI Bank Marketing Dataset, Part 1: Exploratory Data Analysis* (Medium) — public EDA of the same file; notes that `duration` should be dropped for realistic modeling and that macro variables are collinear.
