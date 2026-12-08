# Benchmark evidence

The numbers below are historical, controlled research comparisons on
development datasets, not freshly tuned results on independent data.
Keep exact train/test splits, random seeds, solver settings, dependency
versions and thread limits when reproducing them. Report fit CPU,
wall time, prediction cost and task loss separately.

## Structured regression (Stage182)

16 numerical datasets, 32 outer splits. Paired geometric mean
training CPU/RMSE ratios:

| Reference | CPU ratio | RMSE ratio |
| --- | ---: | ---: |
| Stage108 adaptive regression | 0.806 | 0.924 |
| XGBoost 800 trees | 0.427 | 0.970 |
| CatBoost 800 trees | 0.249 | 1.012 |

Fixed GBDT settings, not equal-budget HPO. Prediction latency may be
worse than XGBoost/CatBoost, and regression uses retained donors.

## Binary classification (Stage196 comparison)

13 reused numerical datasets, 26 splits, three fits per setting.
Geometric ratios to Stage188 logistic and arithmetic mean log loss:

| Strategy | CPU ratio | LL ratio | Mean LL |
| --- | ---: | ---: | ---: |
| logistic | 1.000 | 1.0000 | 0.297696 |
| fixed | 0.476 | 1.0021 | 0.296472 |
| histogram | 0.539 | 0.9686 | 0.295925 |

The histogram route provides a favorable speed/accuracy tradeoff on
this panel, not uniform superiority. LightGBM was stronger under
some aggregate metrics and on several additional datasets. Results
depend on aggregation; near-zero losses can dominate geometric ratios.

## Other tasks

Stage199 checked 11 holdout conditions (9 real, 2 synthetic) against
constant training-derived predictors. All improved the selected task
loss and reported convergence on those conditions. These were
functional checks, not a GBDT comparison. Stage200 adds numerical
oracles for weighted objective functions; weighted and typed paths
have not undergone a new broad competitive benchmark.

Research scripts and raw datasets are kept in a separate workspace.
Public integration tests verify task contracts, numerical identities,
native/reference agreement, input adaptation and persistence.
Performance research must not use outer test labels for model
selection; repeated development-panel results are exploratory.
