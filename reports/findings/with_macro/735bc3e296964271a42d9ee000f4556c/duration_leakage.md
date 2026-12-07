# Duration leakage experiment

Model configuration: XGBoost / initial. Selection ID: 735bc3e296964271a42d9ee000f4556c.

Both variants used the original train and validation identities and the same estimator parameters. The only input difference is call duration. F1 uses a threshold selected separately for each variant on validation.

| Features | Validation AP | Validation ROC-AUC | Validation F1 |
|---|---:|---:|---:|
| Pre-call feature set | 0.4520 | 0.7929 | 0.4876 |
| Pre-call feature set plus duration | 0.6626 | 0.9491 | 0.6529 |

AP change with duration: **+0.2107**. Duration is recorded after the call, so it leaks information unavailable when choosing whom to call. This benchmark uses validation and preserves the saved primary model and test results.
