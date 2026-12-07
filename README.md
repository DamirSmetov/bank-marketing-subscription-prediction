# bank-marketing-subscription-prediction.

Predicting term-deposit subscription (`y`) on the UCI Bank Marketing dataset (`bank-additional-full.csv`).

## Data

Put the raw file at `data/raw/bank-additional-full.csv` (not committed; `data/raw/` is git-ignored).

## Modeling

Run from the repository root after installing `requirements.txt`. The modeling
workflow uses one stratified random split. Validation and test sizes and the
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

## Exploratory analysis (DA workstream)

Run from the repository root:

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
| DA-10 Models with vs without macro | `python -m src.analysis.economic_feature_comparison` | `reports/findings/economic_feature_comparison.md`, `reports/figures/economic_feature_comparison.png`, `reports/tables/economic_feature_comparison*.csv` |
| DA-11 Final model interpretation | `python -m src.analysis.final_model_interpretation` (run after Stage 6b; reads the frozen test outputs and checks them) | `reports/findings/final_model_interpretation.md`, `reports/figures/final_model_interpretation.png`, `reports/tables/final_model_*.csv` |
| DA-12 Business recommendations | — | `reports/findings/business_recommendations.md` |
| DA-13 EDA and business report | — | `reports/eda_business_report.md` |
| DA-14 Final presentation | `npx @marp-team/marp-cli reports/presentation_business.md --pdf --allow-local-files` | `reports/presentation_business.md` (slides source), `reports/presentation_business.pdf` |

`tests/test_business_reports.py` checks that the key numbers in DA-11…DA-14 match the frozen metrics tables and that every linked figure exists.

`src/analysis/time_utils.py` derives the call year from row order (the file is sorted by date; a new year starts when the month goes backwards). The year is an analysis helper for time-based checks, **not** a model feature.

## Tests

```bash
pytest
```

Tests use synthetic data only, so they run without the raw CSV.

## Data pipeline (DE workstream)

Setup:

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

| Task | Command | Main outputs |
|---|---|---|
| DE-01 Raw data loader | `python -m src.data.load` | `src/data/load.py`, `configs/data.yaml` |

`configs/data.yaml` lists numerical/categorical features, the target and leakage columns.
`duration` is known only after the call, so it is excluded from the main pre-call model.
| DE-02 Data quality | `python -m src.data.quality` | `reports/findings/data_quality.md`, `reports/tables/data_quality.csv` |
| DE-03 Cleaning (duplicates, unknown, pdays) | `python -m src.preprocessing.cleaning` | `src/preprocessing/cleaning.py`, `configs/preprocessing.yaml`, `data/interim/bank_clean.csv` (not committed) |
| DE-04 Outlier treatment | `python -m src.preprocessing.outliers` | `reports/findings/outlier_treatment.md`, `reports/tables/outlier_bounds.csv` |
| DE-05 Encoding + scaling (full preprocessor) | `python -m src.preprocessing.pipeline` | `src/preprocessing/pipeline.py`, `reports/tables/feature_names.csv`, `models/preprocessor.joblib` (not committed) |
| DE-06 Feature engineering | `python -m src.features.evaluate` | `src/features/engineering.py`, `reports/findings/feature_engineering.md`, `reports/tables/feature_engineering.csv` |
| DE-07 PCA (optional step) | `python -m src.features.pca` | `reports/findings/pca_analysis.md`, `reports/figures/pca_explained_variance.png`, `reports/tables/pca_*.csv` |
| DE-08 Pipeline validation | `python -m src.preprocessing.validate` | `reports/findings/pipeline_validation.md` |

Full description of the data pipeline (steps, config, decisions, leakage protection): [`docs/data_pipeline.md`](docs/data_pipeline.md).
