# PCA Analysis

PCA is fitted on the train part only (first 70% of rows, after preprocessing:
one-hot + StandardScaler, 61 features). The last 20% of the data is not used.

![Explained variance](../figures/pca_explained_variance.png)

## Components needed

| explained variance | components |
|---|---|
| 80% | 12 |
| 90% | 18 |
| 95% | 23 |
| 99% | 32 |

## Main loadings of the first components

| component | feature | loading |
|---|---|---|
| PC1 | emp.var.rate | 0.507 |
| PC1 | euribor3m | 0.498 |
| PC1 | nr.employed | 0.429 |
| PC1 | cons.price.idx | 0.357 |
| PC1 | previous | -0.267 |
| PC2 | cons.conf.idx | 0.68 |
| PC2 | age | 0.385 |
| PC2 | cons.price.idx | -0.298 |
| PC2 | campaign | -0.277 |
| PC2 | month_jul | -0.21 |
| PC3 | pdays | 0.695 |
| PC3 | previous | 0.505 |
| PC3 | age | 0.311 |
| PC3 | nr.employed | 0.235 |
| PC3 | euribor3m | 0.142 |

## Model check (logistic regression, train 0–70% / validation 70–80%)

| variant | n_features | roc_auc | pr_auc |
|---|---|---|---|
| without PCA | 61 | 0.659 | 0.203 |
| PCA 90% | 18 | 0.639 | 0.217 |
| PCA 95% | 23 | 0.634 | 0.198 |

## Decision

- PCA is available as an optional last step of the pipeline: `pca.enabled: true` in `configs/preprocessing.yaml`.
- It is **off by default**: it does not improve validation scores and makes features hard to interpret
  (SHAP / feature importance would explain components, not real client attributes).
- PCA is only meaningful for linear models / KNN with one-hot + scaling, not for tree models.
