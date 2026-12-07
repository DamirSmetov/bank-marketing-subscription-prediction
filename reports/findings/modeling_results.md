# Modeling results

The active modeling workflow uses a stratified random split. This report
receives findings from the staged modeling commands as they run.

See the [README](../../README.md#historical-results) for the previous
chronological evaluation and the archived stratified random benchmark.


## DummyClassifier baseline

<!-- baseline-run: 71dbec534f56fc36 -->

`DummyClassifier(strategy="prior")` was fitted on 30,421
training rows and evaluated on 7,455 validation rows.
Both partitions were sampled using label stratification.

The classifier assigned a constant positive-class score of
**0.1127**, equal to the training positive rate.
Validation ROC-AUC was **0.5000** and Average Precision was
**0.1127**. The validation positive rate was
**0.1127**, which is the Average Precision
reference for a constant score.

At threshold **0.50**, precision was
**0.0000**, recall was **0.0000**, F1 was
**0.0000**, and accuracy was **0.8873**.

| Actual class | Predicted negative | Predicted positive |
|---|---:|---:|
| Negative | 6,615 | 0 |
| Positive | 840 | 0 |

All validation rows received the same score, so this baseline provides
no ranking among contacts.


## Initial classifier comparison

Run ID: `6a007bcf09424440bcbfb60572d66714`

Stratified random validation: 7,455 observations.
Dummy Average Precision reference: 0.1127.
Highest validation Average Precision: **0.4520** for **XGBoost** (use_macro=True).

| Model | AP without macro | AP with macro | AP change |
|---|---:|---:|---:|
| Decision Tree | 0.3060 | 0.4061 | +0.1002 |
| Random Forest | 0.3993 | 0.4463 | +0.0470 |
| XGBoost | 0.4057 | 0.4520 | +0.0462 |
| HistGradientBoosting | 0.4082 | 0.4480 | +0.0398 |
| Logistic Regression | 0.3890 | 0.4239 | +0.0349 |

AP changes describe this random validation sample.


## Hyperparameter tuning

Run ID: `b68c5dd98ff34e6b9550c0ade1f42029`.
Hyperparameters were selected by mean Average Precision across stratified folds within train. The table is ranked by external validation AP.

| Model | Best CV AP | Validation AP |
|---|---:|---:|
| XGBoost | 0.4295 | 0.4049 |
| Random Forest | 0.4262 | 0.3999 |
| Logistic Regression | 0.4028 | 0.3938 |


## Final model selection

Selection ID: `66bdec5838fd4395b372f365b1c3b673`.

Selected **HistGradientBoosting / initial** by validation Average Precision among candidates without macroeconomic inputs. Precision@200 breaks exact AP ties.

Validation AP: **0.4082**. Precision@200: **0.6900**. The threshold selected by validation F1 was **0.15576953** (validation F1 0.4555).


## Final stratified random test

<!-- final-test: 66bdec5838fd4395b372f365b1c3b673 -->

Model: **HistGradientBoosting**. Test sample: 3,300 observations.

Average Precision was **0.4481** at a test positive rate of **0.1127**. ROC-AUC was **0.7842**.

At the frozen validation threshold of **0.15576953**, precision was 0.4442, recall 0.5242, F1 0.4809, and accuracy 0.8724.

The top 200 contained **117 observed subscriptions**. Precision@200 was 0.5850 and Lift@200 was 5.1895.

This holdout contains randomly selected contacts from the mixed historical periods.


## Hyperparameter tuning

Run ID: `ff66fd9334e34ff0be0e2f35a9d399aa`. Macroeconomic features: `True`.
Hyperparameters were selected by mean Average Precision across stratified folds within train. The table is ranked by external validation AP.

| Model | Best CV AP | Validation AP |
|---|---:|---:|
| Random Forest | 0.4720 | 0.4498 |
| XGBoost | 0.4751 | 0.4476 |
| Logistic Regression | 0.4562 | 0.4281 |


## Final model selection

Selection ID: `735bc3e296964271a42d9ee000f4556c`.

Selected **XGBoost / initial** by validation Average Precision (macroeconomic features: `True`). Precision@200 breaks exact AP ties.

Validation AP: **0.4520**. Precision@200: **0.7100**. The threshold selected by validation F1 was **0.18143457** (validation F1 0.4876).


## Final stratified random test

<!-- final-test: 735bc3e296964271a42d9ee000f4556c -->

Model: **XGBoost** (macroeconomic features: `True`). Test sample: 3,300 observations.

Average Precision was **0.4864** at a test positive rate of **0.1127**. ROC-AUC was **0.8158**.

At the frozen validation threshold of **0.18143457**, precision was 0.4772, recall 0.6183, F1 0.5386, and accuracy 0.8806.

The top 200 contained **115 observed subscriptions**. Precision@200 was 0.5750 and Lift@200 was 5.1008.

This holdout contains randomly selected contacts from the mixed historical periods.


## Final model follow-up

<!-- follow-up: 735bc3e296964271a42d9ee000f4556c -->

The frozen selection is **XGBoost / initial** under stratified random validation. The follow-up reports cover the training gap, the interpretation of model scores, historical contact prioritization, post-call leakage, and sensitivity to time slices.

- [Overfitting](with_macro/735bc3e296964271a42d9ee000f4556c/overfitting.md)
- [Model Explainability](with_macro/735bc3e296964271a42d9ee000f4556c/model_explainability.md)
- [Business Simulation](with_macro/735bc3e296964271a42d9ee000f4556c/business_simulation.md)
- [Duration Leakage](with_macro/735bc3e296964271a42d9ee000f4556c/duration_leakage.md)
- [Temporal Robustness](with_macro/735bc3e296964271a42d9ee000f4556c/temporal_robustness.md)
