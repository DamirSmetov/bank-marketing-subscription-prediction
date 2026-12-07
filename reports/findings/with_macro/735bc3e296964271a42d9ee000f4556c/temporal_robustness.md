# Temporal robustness

Model: XGBoost / initial. Selection ID: 735bc3e296964271a42d9ee000f4556c.

| Derived year | Rows | Positive rate | Mean score | AP | AP above prevalence | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| 2008 | 2242 | 4.4% | 0.0478 | 0.1391 | +0.0949 | 0.6036 |
| 2009 | 920 | 22.3% | 0.1988 | 0.5107 | +0.2879 | 0.7831 |
| 2010 | 138 | 49.3% | 0.4941 | 0.7512 | +0.2585 | 0.7403 |

The positive rate ranges from 4.4% (2008) to 49.3% (2010). Read AP alongside the positive rate of the same slice.

## Feature distribution and importance

The feature profile CSV contains yearly numeric means and standard deviations and categorical shares. Permutation importance measures the drop in AP after shuffling one raw feature within a year. Correlated features can share or mask importance across slices.

- 2008 top three by mean AP decrease: month, euribor3m, cons.price.idx.
- 2009 top three by mean AP decrease: nr.employed, pdays, euribor3m.
- 2010 top three by mean AP decrease: pdays, poutcome, campaign.

Pairwise rank correlations across years:
- 2008 vs 2009: -0.061.
- 2008 vs 2010: 0.209.
- 2009 vs 2010: 0.484.

Years and months are reconstructed from the published row order. Small monthly slices are unstable and single-class months have blank ranking metrics. The frozen model was trained on a stratified random mixture of the same years. These slices describe historical heterogeneity and cannot establish out-of-time robustness or distinguish concept drift from changes in campaign mix.
