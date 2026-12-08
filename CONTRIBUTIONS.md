# Team Contribution Statement

Project: **Bank Marketing: Term-Deposit Subscription Prediction** (Data Mining final project).
Dataset: [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), `bank-additional-full.csv`.

The team split the work into three workstreams. Each member worked in a personal branch and delivered tasks through pull requests into `main`. The team lead (Smetov Damir) set the tasks as GitHub issues and reviewed the work.

| Member | GitHub | Role | Workstream |
|---|---|---|---|
| Zholdasbekova Aidana | `zholdasbekova` | Data analyst, project charter | DA: analysis and business interpretation |
| Orazkulova Aisana | `OAisana` | Data engineer | DE: data pipeline and features |
| Smetov Damir | `DamirSmetov` | ML engineer, team lead | ML: models and evaluation |

## Work by project stage

| Stage | Aidana (DA) | Aisana (DE) | Damir (ML) |
|---|---|---|---|
| 1. Discovery | Project charter (P-01), dataset profiling (DA-01), target imbalance (DA-02), data dictionary (DA-03) | Raw data loader (DE-01), data quality checks (DE-02) | Stratified split, dummy baseline |
| 2. Preparation | Numerical and categorical feature analysis (DA-04, DA-05) | Cleaning: duplicates, `unknown`, `pdays` (DE-03); outliers (DE-04); encoding and scaling pipeline (DE-05) | Metrics and model framework |
| 3. Modeling | Economic indicators (DA-06), customer segments (DA-07) | Feature engineering (DE-06), PCA (DE-07) | Initial models: Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting, XGBoost |
| 4. Experiments | Economic factors and research questions (DA-08), statistical tests (DA-09), models with vs without macro features (DA-10) | Pipeline validation (DE-08) | Hyperparameter tuning, class imbalance (class weights) |
| 5. Evaluation | Final model interpretation (DA-11) | Reproducibility of the pipeline | Final model selection and test evaluation, overfitting check, SHAP explainability, campaign simulation, `duration` leakage, temporal robustness |
| 6. Finalization | Business recommendations (DA-12), EDA and business report (DA-13), final presentation (DA-14) | Technical documentation of the pipeline | ML results report |

## Deliverables (files in the repository)

### Zholdasbekova Aidana (DA)

- Project charter and research questions: `docs/project_charter.md`
- Data dictionary: `docs/data_dictionary.md`
- Analysis code: `src/analysis/` (profiling, target distribution, numerical and categorical EDA, economic analysis, customer segments, statistical tests, macro comparison, final model interpretation)
- Findings DA-01 … DA-11: `reports/findings/dataset_profile.md`, `target_imbalance.md`, `numerical_eda.md`, `categorical_eda.md`, `economic_analysis.md`, `customer_segments.md`, `economic_interpretation.md`, `statistical_analysis.md`, `economic_feature_comparison.md`, `final_model_interpretation.md`
- Figures and tables: `reports/figures/` (distributions, segments, economic, statistical, interpretation), `reports/tables/` (matching CSV files)
- Business recommendations (DA-12): `reports/findings/business_recommendations.md`
- EDA and business report (DA-13): `reports/eda_business_report.md`
- Final presentation (DA-14): `reports/presentation_business.md`, `reports/presentation_business.pdf`
- Tests for the analysis code: `tests/test_dataset_profiling.py`, `test_target_distribution.py`, `test_numerical_eda.py`, `test_categorical_eda.py`, `test_economic_*.py`, `test_customer_segments.py`, `test_statistical_analysis.py`, `test_final_model_interpretation.py`, `test_business_reports.py`, `test_data_dictionary.py`, `test_time_utils.py`

### Orazkulova Aisana (DE)

- Data loading and quality: `src/data/`
- Preprocessing (cleaning, outliers, encoding and scaling pipeline, validation): `src/preprocessing/`
- Feature engineering and PCA: `src/features/`
- Configuration: `configs/data.yaml`, `configs/preprocessing.yaml`
- Findings: `reports/findings/data_quality.md`, `outlier_treatment.md`, `feature_engineering.md`, `pca_analysis.md`, `pipeline_validation.md`
- Pipeline documentation: `docs/data_pipeline.md`
- Tests for the pipeline: `tests/test_data_load.py`, `test_cleaning.py`, `test_outliers.py`, `test_pipeline.py`, `test_features.py`, `test_pca.py`, `test_validate.py`
- README sections for the data pipeline

### Smetov Damir (ML, team lead)

- Modeling code: `src/modeling/` (split, baseline, models, tuning, final evaluation, overfitting, explainability, campaign simulation, leakage experiment, temporal robustness)
- Configuration: `configs/modeling.yaml`, `configs/tuning/`
- Model comparison and tuning results: `reports/experiments/` (`initial_models.csv`, `tuning_results.csv`, `finalists_validation.csv`)
- Final test results: `reports/tables/final_test_metrics.csv`, `reports/tables/with_macro/`, confusion matrices in `reports/figures/`
- Modeling findings: `reports/findings/modeling_results.md`, follow-up reports in `reports/findings/with_macro/`
- SHAP and feature importance: `reports/figures/with_macro/feature_importance/`
- README sections for modeling
- Task planning (GitHub issues) and review of pull requests

## Changes from the original plan

The first plan listed some file names that changed during the project. The content was delivered under these names:

| Planned | Delivered as |
|---|---|
| `notebooks/01_eda.ipynb` | Python scripts in `src/analysis/` (reproducible from the command line, covered by tests) |
| `reports/findings/business_insights.md` | `reports/eda_business_report.md` (DA-13) |
| `docs/business_recommendations.md` | `reports/findings/business_recommendations.md` (DA-12) |
| `src/bank_marketing/data/`, `preprocessing/`, `features/` | `src/data/`, `src/preprocessing/`, `src/features/` |
| `src/bank_marketing/models/`, `evaluation/` | `src/modeling/` |
| `configs/experiments/` | `configs/modeling.yaml`, `configs/tuning/` |
| `reports/tables/model_comparison.csv` | `reports/experiments/initial_models.csv`, `finalists_validation.csv` |
| `reports/findings/model_analysis.md` | `reports/findings/modeling_results.md` |
