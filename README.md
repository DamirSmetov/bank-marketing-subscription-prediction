# Bank Marketing: Term-Deposit Subscription Prediction

Data Mining final project. Main task type: **binary classification** (ranking clients by the probability that they subscribe).

## Team

| Member | GitHub | Role | Workstream |
|---|---|---|---|
| Zholdasbekova Aidana | `zholdasbekova` | Data analyst, project charter | DA: analysis, business report, presentation |
| Orazkulova Aisana | `OAisana` | Data engineer | DE: data pipeline and features |
| Smetov Damir | `DamirSmetov` | ML engineer, team lead | ML: models and evaluation |

## Team contribution statement

Each member worked in a personal branch and delivered tasks through pull requests into `main`. The team lead set the tasks as GitHub issues and reviewed the pull requests.

**Zholdasbekova Aidana (DA)**
- Project charter and research questions RQ1–RQ4 (`docs/project_charter.md`)
- Data dictionary (`docs/data_dictionary.md`)
- Dataset profile, target imbalance, numerical and categorical EDA (DA-01 … DA-05)
- Economic indicators, customer segments, statistical tests (DA-06 … DA-09)
- Models with vs without macro features, final model interpretation (DA-10, DA-11)
- Business recommendations, EDA and business report, presentation (DA-12 … DA-14)
- Analysis code in `src/analysis/` and its tests

**Orazkulova Aisana (DE)**
- Data loader and data quality checks (DE-01, DE-02)
- Cleaning: duplicates, `unknown` values, `pdays` (DE-03)
- Outlier treatment, encoding and scaling pipeline (DE-04, DE-05)
- Feature engineering and PCA (DE-06, DE-07)
- Pipeline validation and documentation (DE-08, `docs/data_pipeline.md`)
- Code in `src/data/`, `src/preprocessing/`, `src/features/`, configs and tests

**Smetov Damir (ML, team lead)**
- Stratified split and dummy baseline
- Five models: Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting, XGBoost
- Hyperparameter tuning and class imbalance handling
- Final model selection and test evaluation (with and without macro features)
- Overfitting check, SHAP explainability, campaign simulation, `duration` leakage, temporal robustness
- Code in `src/modeling/`, task planning (GitHub issues) and pull request review

The detailed statement by project stage, with every delivered file: [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).

## Problem

A Portuguese bank sells term deposits by phone. Most calls end with "no" (only 11.27% of clients subscribe), and every call costs agent time.
The goal is to predict, **before the call**, how likely a client is to subscribe, so the bank can call the most promising clients first.
Only information known before the call is used: `duration` (call length) is known only after the call, so it is excluded from the model (target leakage).

Research questions (RQ1–RQ4): [`docs/project_charter.md`](docs/project_charter.md) §8.

## Dataset

- **Source:** UCI Machine Learning Repository, Bank Marketing (Moro, Cortez & Rita, 2014)
- **Link:** https://archive.ics.uci.edu/dataset/222/bank+marketing
- **File used:** `bank-additional-full.csv` (41,188 rows, 20 input features + target `y`, May 2008 – November 2010)
- **Target:** `y` (yes / no), 11.27% positive

The raw file is **not committed** (`data/raw/` is git-ignored). To get it:

1. Open the link above and click **Download**.
2. Unzip `bank+marketing.zip`, then unzip `bank-additional.zip` inside it.
3. Copy `bank-additional/bank-additional-full.csv` to `data/raw/bank-additional-full.csv`.

The expected SHA-256 of the file is in [`configs/modeling.yaml`](configs/modeling.yaml) (`raw_sha256`).

## Setup

Python 3.10 or newer. Run all commands from the repository root.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Check the setup (tests use synthetic data, so they run without the raw CSV):

```bash
pytest
```

## File structure

```
.
├── configs/                  # YAML settings
│   ├── data.yaml             #   feature lists, target, leakage columns
│   ├── preprocessing.yaml    #   cleaning, outliers, encoding, features, PCA switches
│   ├── modeling.yaml         #   split sizes, random seed, use_macro, final model
│   └── tuning/               #   hyperparameter search spaces
├── data/
│   ├── raw/                  # bank-additional-full.csv (not committed)
│   ├── interim/              # cleaned data (not committed)
│   └── processed/            # (not committed)
├── docs/
│   ├── project_charter.md    # problem, research questions, scope, success criteria
│   ├── data_dictionary.md    # every feature: meaning, type, pre-call or not
│   └── data_pipeline.md      # preprocessing steps and decisions
├── src/
│   ├── data/                 # DE: loading and data quality
│   ├── preprocessing/        # DE: cleaning, outliers, encoding + scaling pipeline, validation
│   ├── features/             # DE: feature engineering, PCA
│   ├── analysis/             # DA: EDA, statistics, economic analysis, model interpretation
│   └── modeling/             # ML: split, baseline, models, tuning, evaluation, follow-up checks
├── tests/                    # pytest unit tests (synthetic data)
├── reports/
│   ├── findings/             # Markdown findings of every task
│   ├── figures/              # PNG charts
│   ├── tables/               # CSV results
│   ├── experiments/          # model comparison, tuning and selection results
│   ├── eda_business_report.md
│   ├── presentation_business.md   # slide source (Marp)
│   └── presentation_business.pdf  # final slides
├── models/                   # saved models (created by the code, not committed)
├── requirements.txt
└── pytest.ini
```

## Run order

Put the raw CSV in `data/raw/` first. Then run the commands **in this order**. Each step only needs the steps above it.

**Step 1. Data pipeline (DE)**

```bash
python -m src.data.load
python -m src.data.quality
python -m src.preprocessing.cleaning
python -m src.preprocessing.outliers
python -m src.preprocessing.pipeline
python -m src.features.evaluate
python -m src.features.pca
python -m src.preprocessing.validate
```

**Step 2. Exploratory analysis (DA-01 … DA-09)**

```bash
python -m src.analysis.dataset_profiling
python -m src.analysis.target_distribution
python -m src.analysis.numerical_eda
python -m src.analysis.categorical_eda
python -m src.analysis.economic_analysis
python -m src.analysis.customer_segments
python -m src.analysis.economic_interpretation
python -m src.analysis.statistical_analysis
```

**Step 3. Modeling (ML)**

```bash
python -m src.modeling.split
python -m src.modeling.baseline
python -m src.modeling.models
python -m src.modeling.tuning
python -m src.modeling.final_evaluation select
python -m src.modeling.final_evaluation test
```

**Step 4. Follow-up checks of the frozen model**

```bash
python -m src.modeling.overfitting
python -m src.modeling.explainability
python -m src.modeling.campaign_simulation
python -m src.modeling.leakage_experiment
python -m src.modeling.temporal_robustness
```

**Step 5. Analysis that uses the model results (DA-10, DA-11)**

```bash
python -m src.analysis.economic_feature_comparison
python -m src.analysis.final_model_interpretation
```

DA-10 and DA-11 read the frozen test outputs from Step 3, so they must run after it.

**Step 6. Slides (optional, needs Node.js)**

```bash
npx @marp-team/marp-cli reports/presentation_business.md --pdf --allow-local-files
```

DA-03 (data dictionary), DA-12 (recommendations) and DA-13 (report) are written documents and have no command.

The sections below describe every step in more detail.

## Data pipeline (DE workstream)

The pipeline turns the raw CSV into the 61 numeric features the models are trained on. Every step that learns something from the data is fitted on the training set only, so nothing from the test set leaks into training. In model code it is one line: `Pipeline([("pre", build_preprocessor()), ("clf", model)])`.

| Step | Command | Main outputs |
|---|---|---|
| Load the data and check its schema | `python -m src.data.load` | `configs/data.yaml` describes the columns, the target and the leakage column |
| Data quality report | `python -m src.data.quality` | `reports/findings/data_quality.md`, `reports/tables/data_quality.csv` |
| Duplicates, `unknown` values, `pdays = 999` | `python -m src.preprocessing.cleaning` | `data/interim/bank_clean.csv` (not in git) |
| Outliers | `python -m src.preprocessing.outliers` | `reports/findings/outlier_treatment.md`, `reports/tables/outlier_bounds.csv` |
| Full pipeline: encoding and scaling | `python -m src.preprocessing.pipeline` | `reports/tables/feature_names.csv`, `models/preprocessor.joblib` (not in git) |
| Extra features (off by default) | `python -m src.features.evaluate` | `reports/findings/feature_engineering.md`, `reports/tables/feature_engineering.csv` |
| PCA (off by default) | `python -m src.features.pca` | `reports/findings/pca_analysis.md`, `reports/figures/pca_explained_variance.png` |
| Leakage and reproducibility checks | `python -m src.preprocessing.validate` | `reports/findings/pipeline_validation.md` |

`duration` is left out of every model because it is only known after the call. All settings are in `configs/preprocessing.yaml`, and [`docs/data_pipeline.md`](docs/data_pipeline.md) explains each step and the reasons behind it.

## Exploratory analysis (DA workstream)

| Task | Command | Main outputs |
|---|---|---|
| DA-01 Dataset profile | `python -m src.analysis.dataset_profiling` | `reports/findings/dataset_profile.md`, `reports/tables/dataset_profile.csv` |
| DA-02 Target imbalance | `python -m src.analysis.target_distribution` | `reports/findings/target_imbalance.md` |
| DA-03 Data dictionary | — | `docs/data_dictionary.md` |
| DA-04 Numerical distributions | `python -m src.analysis.numerical_eda` | `reports/findings/numerical_eda.md`, `reports/figures/numerical_distributions/`, `reports/tables/numerical_summary.csv` |
| DA-05 Categorical distributions | `python -m src.analysis.categorical_eda` | `reports/findings/categorical_eda.md`, `reports/figures/categorical_distributions/`, `reports/tables/categorical_*.csv` |
| DA-06 Economic indicators | `python -m src.analysis.economic_analysis` | `reports/findings/economic_analysis.md`, `reports/figures/economic_correlations.png`, `reports/tables/economic_*.csv` |
| DA-07 Customer segments | `python -m src.analysis.customer_segments` | `reports/findings/customer_segments.md`, `reports/figures/customer_segments/`, `reports/tables/customer_segments.csv` |
| DA-08 Economic factors vs research questions | `python -m src.analysis.economic_interpretation` | `reports/findings/economic_interpretation.md`, `reports/figures/economic_interpretation.png`, `reports/tables/economic_interpretation_*.csv` |
| DA-09 Statistical significance | `python -m src.analysis.statistical_analysis` | `reports/findings/statistical_analysis.md`, `reports/figures/statistical_effects.png`, `reports/tables/statistical_tests*.csv` |
| DA-10 Models with vs without macro | `python -m src.analysis.economic_feature_comparison` (run after Stage 6b) | `reports/findings/economic_feature_comparison.md`, `reports/figures/economic_feature_comparison.png`, `reports/tables/economic_feature_comparison*.csv` |
| DA-11 Final model interpretation | `python -m src.analysis.final_model_interpretation` (run after Stage 6b; reads the frozen test outputs and checks them) | `reports/findings/final_model_interpretation.md`, `reports/figures/final_model_interpretation.png`, `reports/tables/final_model_*.csv` |
| DA-12 Business recommendations | — | `reports/findings/business_recommendations.md` |
| DA-13 EDA and business report | — | `reports/eda_business_report.md` |
| DA-14 Final presentation | `npx @marp-team/marp-cli reports/presentation_business.md --pdf --allow-local-files` | `reports/presentation_business.md` (slides source), `reports/presentation_business.pdf` |

`tests/test_business_reports.py` checks that the key numbers in DA-11…DA-14 match the frozen metrics tables and that every linked figure exists.

`src/analysis/time_utils.py` derives the call year from row order (the file is sorted by date; a new year starts when the month goes backwards). The year is an analysis helper for time-based checks, **not** a model feature.

## Modeling (ML workstream)

The modeling workflow uses one stratified random split. Validation and test sizes and the
random seed are defined in [`configs/modeling.yaml`](configs/modeling.yaml).
With the current data, the partitions have 30,421 training rows, 7,455
validation rows, and 3,300 test rows.

| Stage | Command | Main outputs |
|---|---|---|
| 1. Stratified split | `python -m src.modeling.split` | Partition sizes and positive rates in the terminal |
| 2. Dummy baseline | `python -m src.modeling.baseline` | `reports/tables/baseline_metrics.csv` |
| 3. Initial models | `python -m src.modeling.models` | `reports/experiments/initial_models.csv` |
| 5. Hyperparameter tuning | `python -m src.modeling.tuning` | `reports/experiments/with_macro/tuning_results.csv` |
| 6a. Select model and threshold | `python -m src.modeling.final_evaluation select` | `reports/experiments/with_macro/finalists_validation.csv`, `models/with_macro/final_model.joblib` |
| 6b. Evaluate the frozen model | `python -m src.modeling.final_evaluation test` | `reports/tables/with_macro/final_test_metrics.csv`, classification report, test predictions, and `reports/figures/with_macro/confusion_matrix.png` |

The separate Stage 4 resampling experiment was retired. Initial models use
class weights where configured. Tuning searches class weights for Logistic
Regression and Random Forest and positive-class weights for XGBoost. All
preprocessing fits inside each training fold. Searches use stratified CV and
optimize Average Precision (AP). The active configuration sets
`final_model.use_macro: true` for both tuning and selection. Selection compares
the initial and tuned candidates on validation and freezes the F1 threshold
before final test evaluation. The no-macro results remain at their original
paths. The macro run reuses the stratified test sample, so its test metrics
are a follow-up comparison on the same holdout. Written findings go to
[`reports/findings/modeling_results.md`](reports/findings/modeling_results.md).

The active test estimates performance on held-out contacts from the same
historical mixture. A later campaign requires a separate out-of-time evaluation.

### Follow-up stages

After the final test has produced a saved model and predictions, run
the commands in order. The follow-up stages use those artifacts and do not
change the frozen selection.

| Stage | Command | Outputs |
|---|---|---|
| 6c. Overfitting check | `python -m src.modeling.overfitting` | Train and validation AP and their gap |
| 7. Explainability | `python -m src.modeling.explainability` | XGBoost gain, global SHAP, local waterfall plots, and feature contributions |
| 8. Campaign simulation | `python -m src.modeling.campaign_simulation` | Top-200 and random reference metrics with call-cost sensitivity scenarios |
| 9. Duration leakage | `python -m src.modeling.leakage_experiment` | Paired validation results with and without call duration |
| 10. Temporal robustness | `python -m src.modeling.temporal_robustness` | Monthly and yearly metrics, feature distributions, and permutation importance stability |

Each follow-up report uses the frozen model's selection ID in its output path.
The active macro model writes Markdown to
`reports/findings/with_macro/<selection_id>/`. Structured outputs go to the
corresponding `with_macro/<selection_id>/` directory under `reports/tables/` or
`reports/experiments/`. Explanation figures and their source tables go to
`reports/figures/with_macro/feature_importance/<selection_id>/`.
The duration comparison refits two isolated copies and scores validation only.
Temporal slices describe the existing stratified random test. A new period is
needed to evaluate future campaigns independently.

### Historical results

| Protocol | Model | Validation AP | Test AP | Test positive rate | Test ROC-AUC | Precision@200 | Lift@200 |
|---|---|---:|---:|---:|---:|---:|---:|
| Chronological V1 | Tuned XGBoost without macro | 0.3500 | 0.5558 | 0.4894 | 0.5898 | 0.5700 | 1.1647 |
| Stratified random with macro | Initial XGBoost with macro | 0.4520 | 0.4864 | 0.1127 | 0.8158 | 0.5750 | 5.1008 |
| Prior stratified random benchmark | HistGradientBoosting without macro | 0.4082 | 0.4481 | 0.1127 | 0.7842 | 0.5850 | 5.1895 |

The chronological V1 test covered September 2009 through November 2010.
It found 114 subscriptions among the top 200 contacts. The expected count
from random selection in that pool was 97.9. The archived results of the prior
random run remain in
[`reports/experiments/stratified_random/8c26112391344025bfeccbea4d2743c6/`](reports/experiments/stratified_random/8c26112391344025bfeccbea4d2743c6/).
The protocols evaluate different cohorts, so compare AP alongside each test's
positive rate.

## Tests

```bash
pytest
```

Tests use synthetic data only, so they run without the raw CSV.
