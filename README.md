# bank-marketing-subscription-prediction.

Predicting term-deposit subscription (`y`) on the UCI Bank Marketing dataset (`bank-additional-full.csv`).

## Data

Put the raw file at `data/raw/bank-additional-full.csv` (not committed; `data/raw/` is git-ignored).

## Exploratory analysis (DA workstream)

Run from the repository root:

| Task | Command | Main outputs |
|---|---|---|
| DA-01 Dataset profile | `python -m src.analysis.dataset_profiling` | `reports/findings/dataset_profile.md`, `reports/tables/dataset_profile.csv` |
| DA-02 Target imbalance | `python -m src.analysis.target_distribution` | `reports/findings/target_imbalance.md` |
| DA-03 Data dictionary | — | `docs/data_dictionary.md` |
| DA-04 Numerical distributions | `python -m src.analysis.numerical_eda` | `reports/findings/numerical_eda.md`, `reports/figures/numerical_distributions/`, `reports/tables/numerical_summary.csv` |
| DA-05 Categorical distributions | `python -m src.analysis.categorical_eda` | `reports/findings/categorical_eda.md`, `reports/figures/categorical_distributions/`, `reports/tables/categorical_*.csv` |

## Tests

```bash
pytest
```

Tests use synthetic data only, so they run without the raw CSV.
