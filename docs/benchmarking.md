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


## Wide input and distribution (Stage201)

Fixed-policy development checks, single fit per setting with one BLAS
thread. Sparse-signal synthetic regression: n=1200, 900 training,
300 test, three seeds each at d=128/512/2048/4096. All 36 true signal
axes selected; mean RMSE .260/.306/.278/.267 respectively. Median
training CPU 1.927/1.606/1.708/1.961 seconds; fixed prefix controls
RMSE 2.464/2.662/2.679/2.711. Oracle true-three-axis CERM means
.232/.240/.227/.222, not a deployable comparison. Distributed linear
signal n=1800 at d=128 and 512: projection-enabled RMSE .205/.506
versus .840/1.033 for selected axes only (three seeds each).
Digits with 176 real-image-derived features (raw pixels plus horizontal
and vertical differences) gives mean log loss .123 versus .095 for the
64 raw pixel baseline, accuracy .961 versus .970. Wide screening can
lose predictive information; no general improvement is claimed.

Distribution checks use disjoint point-training, reference, conformal,
and test rows. Four heteroscedastic synthetic trials: 90% coverage
.905 global vs .913 conditional, width 4.484 vs 3.563 and mean
pinball .3333 vs .3106 over 19 quantiles. Four homoscedastic trials
all fall back to the identical global distribution. Five reused real
regression datasets, two splits each: mean 90% coverage .919 global
vs .912 conditional, geometric width ratio .954 and pinball ratio .987.
Conditional partition selected on 5/10 real splits. These are small
exploratory functional comparisons, not conditional coverage guarantees
or competitive GBDT evaluations. All metrics are test-derived; no test
labels enter fitting or calibration.
