# Modeling results

## DummyClassifier baseline

<!-- baseline-run: e1995a2b6f8c65e3 -->

`DummyClassifier(strategy="prior")` was fitted on 30,421
training rows (2008-05 through 2009-04) and evaluated on
7,455 validation rows
(2009-05 through 2009-08).

The classifier assigned a constant positive-class score of
**0.0627**, equal to the training positive rate.
Validation ROC-AUC was **0.5000** and Average Precision was
**0.1498**. The validation positive rate was
**0.1498**, which is the Average Precision
reference for a constant score.

At threshold **0.50**, precision was
**0.0000**, recall was **0.0000**, F1 was
**0.0000**, and accuracy was **0.8502**.

| Actual class | Predicted negative | Predicted positive |
|---|---:|---:|
| Negative | 6,338 | 0 |
| Positive | 1,117 | 0 |

All validation rows received the same score, so this baseline provides
no ranking among contacts.
