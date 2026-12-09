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


## Multi-output and weighted calibration (Stage202)

Independent point-training/reference/conformal/test partitions, fixed
policy, four splits per multi-output scenario. Correlated synthetic
heteroscedastic responses use 1000 point-training rows, 500 reference,
500 conformal and 1000 test rows. Energy heating/cooling is a reused
real panel with half training, quarter held-out calibration, quarter
test. Target simultaneous coverage 90%; the marginal method instead
targets 90% separately per output. Means across splits:

| Scenario | Marginal intervals: joint coverage | Max-score: joint coverage | Bonferroni: joint coverage | Max-score / Bonferroni mean width ratio |
| --- | ---: | ---: | ---: | ---: |
| Synthetic K=2 | .8705 | .91125 | .9440 | .83767 |
| Synthetic K=5 | .75225 | .89875 | .9505 | .69305 |
| Synthetic K=10 | .6335 | .9080 | .95125 | .66917 |
| Energy K=2 | .859375 | .882813 | .925781 | .87324 |

Width ratios are means of paired per-split ratios. The methods have
different realized coverage, so smaller width is not an unconditional
superiority claim. Empirical coverage averaged over a small number of
splits can fall below 90% even when the theoretical marginal guarantee
holds under its assumptions.

A second synthetic experiment changes a binary covariate's prevalence
from .15 (source) to .75 (target), leaving Y|X unchanged. The true
density ratios are 5 for the high-noise group and .25/.85 otherwise.
Eight independent trials per output count, 700 source training, 500
reference, 500 conformal and 1800 target test rows. Global reference
CDFs (conditional=False) isolate the weighting mechanism. Target
90% whole-vector coverage:

| Outputs | Unweighted | Reference weights only | Importance conformal |
| --- | ---: | ---: | ---: |
| 1 | .552569 | .888333 | .908125 |
| 3 | .519583 | .733889 | .894792 |

Mean widths for K=1 are 2.254/6.335/6.791; for K=3 they are
3.869/5.783/7.801. Mean effective conformal sample size in importance
mode is 132.9 of 500. No infinite intervals in these simulated trials.
The example uses exact, not estimated, ratios and deliberately large
shift. These are functionality/coverage checks, not a broad efficiency
or predictive-accuracy benchmark.


## Known offsets and exposures (Stage203)

Fixed synthetic checks, four independent seeds for each of five losses,
1200 training and 600 test rows. Known offsets have standard deviation
0.7 (identity or log-link scale); Poisson also has positive variable
exposures multiplied by three at test time. Compare CERM with and without
supplying the known terms. No optimization on test data.

| Loss / metric | Ignore known terms | Supply known terms |
| --- | ---: | ---: |
| Poisson deviance | 15.761830 | 1.133598 |
| Gamma deviance | .848988 | .351605 |
| Tweedie deviance (p=1.5) | 1.843682 | 1.220032 |
| Squared RMSE | .795923 | .322221 |
| Median pinball | .308693 | .122838 |

Unweighted rate fitting followed by multiplication by the known scale
gives Poisson deviance 1.327663, versus 1.133598 for the correct
exposure-weighted objective (14.6% lower mean deviance). Manual
transformation with the same helper exactly reproduces the rate
predictions in all four trials. Independent direct shifted-objective
oracles are covered by unit tests. These are deliberately designed
known-information simulations, not evidence of broad GBDT superiority.
All iterative heads reported convergence on these settings.


## Portable inference replay (Stage204)

Replay the same 32 regression and 78 binary model conditions used by
previous stages. Export each model, restore it, and compare the entire
held-out point predictions or class-probability arrays. All arrays
matched exactly on the reference numerical stack; classification labels
and decision scores matched too. The historical RMSE/log-loss metrics
are unchanged. Stage201's 18 scalar distribution conditions and
Stage202's 32 multi-output/shift conditions also match their historical
metrics and the exported interval arrays (including both Stage201
strategies and all Stage202 strategies).

| Metric | Regression (32) | Binary (78) |
| --- | ---: | ---: |
| Portable bytes, median | 114911 | 17388 |
| Portable / fitted pickle size, paired geometric mean | .31714 | .31819 |
| Export CPU, median seconds | .003934 | .003032 |
| Load CPU, median seconds | .002710 | .002487 |
| Portable / fitted prediction CPU, paired geometric mean | .87995 | .73858 |

Single fit/export/load, warm batch inference median of three timings.
The comparison is against pickle protocol 5 of the same fitted model,
not a compressed baseline or a latency SLA. This is a reused development
panel; measurements ran alongside distribution replay and can vary
with system load. Size depends on retained donor and calibration data.

A separate 11-model functional panel was exported on NumPy 1.26.4,
SciPy 1.11.4, pandas 2.1.4 and loaded using the 18-file inference-only
runtime. All 32 evaluated output arrays matched on the reference stack;
the latest dependency stack (NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2)
had maximum absolute difference 8.44e-14. These were the two local VM
environments, not a cross-OS test or proof for every possible dataset.


## Fused C++ training experiment (Stage206)

Fixed historical panel, 16 regression datasets x2 splits and 13 binary
datasets x2 splits (default histogram strategy). Compare an immutable
Stage205 source archive under a separate Python module namespace against
the opt-in Stage206 C++ implementation in the same process. One BLAS
thread, three alternating fits per condition; median process CPU time,
warm imports/kernels, no outer-test selection. Final results:

| Metric | Regression (32) | Binary (26) |
| --- | ---: | ---: |
| Stage206/205 fit CPU paired geometric mean | .930849 | .912183 |
| Ratio of summed per-condition median fit CPU | .908092 | .856253 |
| Faster conditions | 32/32 | 25/26 |
| Paired geometric metric ratio | 1.000000000000001 | 1.0 |
| Exact full held-out prediction arrays | 11/32 | 26/26 |
| Maximum absolute prediction difference | 2.0322e-12 | 0 |

The opt-in C++ replay across the full historical 110 point conditions
also preserves all 78 binary log losses exactly, with maximum absolute
RMSE difference 1.2824e-14 for the 32 regression conditions. The
default path reproduces all 110 historical metrics exactly. Portable
restoration matches each fitted model exactly on this numerical stack.

Microbenchmarks (nine alternating calls, warmed, same VM) isolate
fused operations: at 512 pilot rows, 57-feature split moment calculation
uses .447 of reference CPU; 64-feature primitive matrix construction
uses .231. Local linear candidate evaluation (1000 query rows, fixed
neighbor lists, d=4/8/12) uses .402/.453/.526. Binary histogram search
at 3450x57 and 14265x10 uses .638/.357. Weighted Hessian setup and
SYRK together are still BLAS-dominated, with .925-.991 of reference
CPU for the measured sizes. These measurements were made before the
final bounded fold-screen tiling and pair-screen reuse; the listed
isolated kernels were unchanged by those edits. Split64 traced
Python/NumPy peak allocation fell from 86145851 to 31999755 bytes;
tracemalloc excludes native scratch (the C++ split adds at most the
row/axis bin table and two candidate-by-64 scratch tables), so this
is not a process RSS measurement. First C++ compilation wall time
was about .86s, excluded from steady-state fit timings.

No accuracy, throughput or speed advantage over competing GBDT
estimators is claimed by this experiment. A small number of datasets
and a reused development panel do not establish a universal speedup.
The default remains non-C++ because cold compilation can dominate
short-lived fits. Subsequent work should improve reuse of full-row
designs, residual smoothing and Newton curvature/preconditioners.


## Stage207 reuse experiments

Reference is the Stage206 C++-enabled source archive loaded under a
separate module namespace, not Stage205 or a different BLAS stack.
Paired warmed process CPU medians (two alternating repetitions per
condition); one thread. Historical panel: 32 squared-regression and
26 default binary-histogram conditions. Separate 8-dataset larger
regression panel: 6,144 to 40,455 training rows, one fixed outer split
per dataset, seed 20762. These datasets were available from earlier
research and are not a fully untouched external benchmark.

| Arm / numerical stack | Conditions | CPU geometric ratio | CPU sum ratio | Metric geometric ratio |
| --- | ---: | ---: | ---: | ---: |
| Full-view reuse, historical regression / system BLAS | 32 | .95438 | .95237 | 1.0 |
| Native curvature + scaled inner factor, histogram / system BLAS | 26 | .87420 | .78132 | 1.000000000007 |
| Scaled inner factor, histogram / OpenBLAS | 26 | .99371 | .98600 | 1.000000000007 |
| Full-view reuse, larger regression / system BLAS | 8 | .98258 | .97101 | 1.0 |
| Adaptive approximate view selection / system BLAS | 8 | .59805 | .57748 | 1.002406 |
| Adaptive approximate view selection / OpenBLAS | 8 | .61448 | .61070 | 1.002406 |

Full-view regression is exact on the 32 reference conditions. The
combined reuse arm replays all 110 historical point conditions:
max RMSE difference vs Stage206 zero; max binary log-loss difference
3.91e-11; each fitted model's portable prediction arrays identical.
On the reference binary histogram timing panel, the selected scale
arm has max absolute probability difference 3.70e-9. Recognized
OpenBLAS uses its original optimized Gram/PCG instead of the native
curvature kernel. Native Gram microbenchmarks on system BLAS showed
.178-.450 of reference CPU, but 1.61-4.79 times OpenBLAS CPU.
Consequently a universal native speedup would be misleading.

The adaptive approximate arm queries .390/.403 of the full view-row
pairs on the larger reference/OpenBLAS panels, with max per-condition
RMSE ratio 1.011902 on both. The historical 32 regression conditions
give geometric CPU ratio .90279, metric ratio .999841 and worst RMSE
ratio 1.004955. Do not treat average accuracy as a uniform guarantee.

An earlier single-repeat large panel (same datasets, seed 20761)
promoted a fixed 4 or 6 views after 128 pilot rows. Fixed4 CPU
geomean .48520, RMSE geomean 1.002917, worst 1.016577; fixed6
.62822, 1.000930, worst 1.005790. Neither is a stable half-time,
no-accuracy-loss result. Fixed-budget trial implementations are not
shipped. Rejected experiments include sampled-curvature refresh
plus penalty-path iterative screening (more HVPs offset fewer
Hessian rebuilds), certified clipped-improvement view bounds
(no views pruned), and row-restricted Schur gain upper bounds
(reduced cross calculations but overhead offset savings). The
prototype results are retained in the VM research evidence.
No competitor speed or accuracy improvement is claimed here.


## Stage208 shared-neighbor experiments

Same-process separate frozen Stage207 namespace, opt-in Stage206/207
full-bank training, single thread and warmed compilation. Three
alternating fits per historical condition (32), two per larger
condition (8; Stage207 large panel, seed20762). The final larger
reference panel required a separate run of its last case after a
tool timeout. CPU time is paired median process CPU, not cold latency.

| Panel | Shared Gram CPU geometric ratio | Fused metric and Gram CPU geometric ratio |
| --- | ---: | ---: |
| Historical, system BLAS | .927541 | .903466 |
| Historical, OpenBLAS | .952258 | .928963 |
| Larger, system BLAS | .871537 | .835846 |
| Larger, OpenBLAS | .925786 | .881434 |

Shared Gram maintains RMSE to numerical precision in all measured
conditions; maximum per-condition relative change below 4e-14. Full
prediction differences can be larger in absolute units on large-scale
targets (max 2.60e-8 in the larger reference panel). Fused search
changes neighbor sets: geometric RMSE ratios .999914/.999915
historical, 1.000353/1.000352 larger, worst 1.004029 on both larger
stacks. Exact shared search is also not equivalent to the former
approximate search; larger reference CPU .945885 (sum 1.030105),
worst RMSE ratio 1.002073. Fixed-bandwidth prefixes changed accuracy
substantially in trials and are not shipped. The original per-k
Gaussian bandwidth is retained.

Microbenchmarks compare both the previous NumPy/native routes and
an independent-k C++ control built with the same compiler flags.
SIMD-friendly shared products reduce independent C++ CPU by roughly
18-34% at d=4..12; the much larger speedup at d>=16 versus the
previous implementation also includes native compilation benefits.
First row-wise shared-moment prototype was not consistently faster
than independent native computation. Fused tree-to-moment execution
reduces intermediate arrays, not a measured whole-process RSS claim.
Both options remain experimental. No end-to-end half-time or
competitor superiority claim.


## Stage209 migrated-head experiments

Frozen Stage208 archive versus independently opt-in Stage209,
same process, one BLAS thread, two alternating fits per condition,
paired median process CPU. Confirmation seeds 20931/20932 differ
from the initial development trials. Multiclass: iris, wine,
digits, red/white wine quality (exclude classes with fewer than four
rows so stratified splits are feasible). Multilabel: synthetic five
labels, weighted and unweighted. Huber: seven real datasets.
Multi-output squared: real energy heating/cooling plus synthetic
linear and nonlinear three-output conditions. No fresh external
benchmark or competing estimator comparison.

| Arm | Conditions | CPU geo, system / OpenBLAS | Metric geo, system / OpenBLAS |
| --- | ---: | ---: | ---: |
| Preconditioned multiclass | 10 | .842948 / .775723 | .999999985 / 1.000000002 |
| Preconditioned multilabel | 4 | .304289 / .299455 | .999999991 / .999999994 |
| Preconditioned Huber | 14 | .273971 / .294649 | .999999935 / 1.000000014 |
| Guarded Huber enrichment | 14 | 1.099432 / .982819 | .674887 / .674887 |
| Guarded multi-output enrichment | 6 | 5.120906 / 3.896937 | .804226 / .804226 |

Metrics: multiclass log loss, mean per-label log loss, mean Huber
loss (delta=1), pooled RMSE. Preconditioned path maintains the same
objective and basis, not bitwise equivalence to the previous optimizer;
maximum relative metric deterioration below 4e-7 in these panels.
No new convergence warnings in the measured preconditioned conditions,
versus 9 reference /11 latest warnings across the original heads.
Small iris/wine systems use the original solver; timing variation
there is not a claimed algorithmic gain.

Guarded Huber accepts 10/14, multi-output 4/6. Huber summed CPU
ratios .835106/.761109 (geometric ratio differs because workloads
have different costs). Multi-output accepted energy cases have
RMSE ratios .531566/.585902; two nonlinear synthetic cases
.896203/.969350, two linear cases reject. The extra validation and
structure work makes multi-output much slower in relative terms:
roughly .009-.015s original versus .042-.077s enriched on reference.
This is a precision experiment, not a speedup. Both opt-ins remain
off by default. Initial unguarded loss-conditional/rich trials
sometimes improved digits and energy but worsened wine-quality,
multilabel and synthetic Tweedie cases; broad unconditional
dictionary enlargement is not adopted. Quantile and GLM structure
improvements are still open research. All retained reference
models use existing portable recipes; predictions compare within
1e-12 in the confirmation script. A later row-major coefficient
layout fix eliminated the observed 5.55e-16 same-stack portable
softmax discrepancy without changing the mathematical solution.


## Stage210 multiclass structure and solver

Frozen Stage209 archive with its preconditioned solver enabled versus
independent Stage210 Newton-only and adaptive modes, single thread,
paired alternating two-repeat process CPU medians. Fixed-budget
scikit-learn HistGradientBoostingClassifier: max_iter=150,
learning_rate=.1, max_leaf_nodes=31, min_samples_leaf=20,
l2_regularization=1, early_stopping=False. This is one untuned GBDT
baseline, not a CatBoost/XGBoost comparison or a universal ranking.

New public UCI Pendigits (7494/3498 official train/test), Optdigits
(3823/1797), and Statlog Satimage (4435/2000); source bytes and SHA256
retained in the VM evidence manifest. Development used only the
official training partitions. Initial official test evaluation was
performed after the selection rule was frozen. The subsequent Newton
and zero-coefficient export changes preserve the objective and
selection rule; final timing repeats use the same official tests
and therefore are not a new untouched accuracy panel.

| Official test / OpenBLAS | Stage209 LL | Adaptive LL | HGB LL | Stage209 CPU s | Newton-only CPU s | Adaptive CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pendigits | .113788 | .113348 | .144382 | 4.0076 | .9688 | 3.6146 |
| Optdigits | .130301 | .130301 | .124166 | 4.3505 | 1.4884 | 2.4433 |
| Satimage | .284927 | .257191 | .279595 | 2.3546 | .8355 | 3.2072 |

| Panel | Newton-only CPU geometric ratio | Adaptive CPU geometric ratio | Adaptive LL geometric ratio |
| --- | ---: | ---: | ---: |
| Official 3, system BLAS | .521973 | 1.444986 | .965193 |
| Official 3, OpenBLAS | .308458 | .883637 | .965193 |
| Historical 10, system BLAS | .636478 | 1.332390 | .991818 |
| Historical 10, OpenBLAS | .505443 | 1.090175 | .991818 |

Historical seeds 21031/21032, iris, wine, digits, red/white wine
quality (classes with fewer than eight rows excluded for stratified
splits). Small iris/wine conditions retain old heads; short timing
ratios are noisy. Adaptive representation accepted 2/3 official
conditions and 5/10 historical conditions, including ridge-only
acceptance. Worst historical relative LL deterioration .0161%;
Newton-only worst relative LL change across both stacks and all
conditions below 8.5e-7, max probability difference 9.33e-6.
No Newton fallbacks on these panels. The official test adaptive
LL geometric ratio versus HGB is .911712, wins 2/3; historical
wins 7/10, but accuracy can differ (e.g. Satimage adaptive .896
versus HGB .913; white wine quality HGB much better accuracy).
No general accuracy dominance claim.

Initial uncompressed projection/tensor and class-pair shape
experiments had limited success; local radial spans were more
promising. The initial development-split Pendigits LL improvement
of about 38% reduced to about .39% on its official test partition.
Preserve that limitation. The initial adaptive OpenBLAS official
CPU geomean was about 2.66 times Stage209; Newton-PCG cuts this to
.884 with the same selected structures and metrics. On system BLAS
adaptive is still slower. Exported Pendigits/Satimage size changes
2455559 -> 243499 and 2817001 -> 320459 bytes, respectively; old
Stage209 v1 reader and current reader agree with training model within
3.45e-15 on final OpenBLAS official test predictions. All options
remain experimental and disabled by default.


## Stage211 multi-output shared profiles

Frozen Stage210 archive. Baseline is its original shared dictionary,
and guarded is Stage209 enrichment enabled on that same archive.
One thread, paired alternating warmed process CPU medians: five
repeats on historical six conditions (same seeds 20931/20932 and
datasets as Stage209); two on new large SARCOS and the system BLAS
external panel, three on the other two OpenBLAS external cases.
All new external split policies and source-byte hashes are recorded
in the VM evidence. Development sampled only the external training
partitions before the final adaptive policy was fixed. The system
BLAS replay is not a second independent test panel.

| Panel | Profile CPU / guarded | Adaptive CPU / guarded | Profile RMSE / guarded | Adaptive RMSE / guarded |
| --- | ---: | ---: | ---: | ---: |
| Historical 6, system BLAS | .704378 | 1.130996 | 1.0 | .941472 |
| Historical 6, OpenBLAS | .767713 | 1.208698 | 1.0 | .941472 |
| New external 3, system BLAS | .467106 | .777115 | 1.0 | .993932 |
| New external 3, OpenBLAS | .475480 | .783275 | 1.0 | .993932 |

Ratios are geometric means. Historical guarded RMSE relative to
basic shared dictionary .804226; adaptive .757157, i.e. 24.3%
lower, but the six conditions are reused development evidence
(one real multi-output dataset and four synthetic conditions).
Historical adaptive improves the two nonlinear synthetic splits
by about 14/19% relative to guarded; energy and linear controls
unchanged. Profile still costs 3.71/3.02 times the basic dictionary
on the small historical panel. No stable half-time target claim
versus the basic model. External profile summed CPU / guarded
.394919/.403926 (system/OpenBLAS). Max profile prediction difference
relative to guarded across measured panels 3.03e-9 (system BLAS
air pollution); on historical six <=7.16e-13. These are empirical
parity checks, not universal equality on near-tied dictionary scores.

New held-out real panels:
- SARCOS inverse dynamics, 21 features, 7 targets, published
  train/test 44484/4449 (gaussianprocess.org/gpml/data/).
- UCI Beijing Multi-Site Air-Quality (Aotizhongxin), 9 weather/calendar
  features, 4 concurrent pollutant targets PM2.5, PM10, NO2, O3.
  Complete cases, <=2014 train 14765, 2015 test 8331; no target
  pollutant proxies in features. Not an independent-site test.
- UCI Parkinsons Telemonitoring, 19 features, motor/total UPDRS,
  subject-disjoint GroupShuffleSplit(seed21131,test_size=.25),
  4343/1532 rows. Subject ID and both targets excluded from X.
  This is a research split, not a clinical evaluation.

| OpenBLAS | Basic RMSE | Guarded/Profile RMSE | Adaptive RMSE | HGB RMSE | Guarded CPU s | Profile CPU s | Adaptive CPU s | HGB CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SARCOS | 2.407368 | 2.227255 | 2.157389 | 1.490198 | 1.1030 | .4081 | .6091 | 8.5242 |
| Air pollution | 57.720411 | 56.985858 | 56.985858 | 59.255187 | .1747 | .0897 | .1520 | 1.4550 |
| Parkinsons | 16.939715 | 19.839096 | 20.110957 | 10.738321 | .1132 | .0640 | .1132 | .9328 |

HGB = independent per-output MultiOutputRegressor wrapping fixed
HistGradientBoostingRegressor(max_iter=150,learning_rate=.1,
max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=1,
early_stopping=False,n_jobs=1 at wrapper). No hyperparameter search,
CatBoost or XGBoost comparison. Pooled RMSE uses original output
scales; training-standard-deviation normalized pooled RMSE is
also saved. External adaptive normalized RMSE geometric ratio
.997561 versus basic; raw RMSE ratio 1.016522, i.e. worse overall.
Parkinsons row-level development split suggested strong improvement,
but the subject-disjoint test reveals a large failure of both
enriched dictionaries. The random row-level internal guard cannot
certify generalization across subjects or future periods; patient
or time metadata-aware selection remains open. This is not a
diagnostic or clinical prediction claim. SARCOS remains materially
less accurate than the HGB comparison despite faster fitting.
Initial simultaneous rich pool trials were not retained; final
incremental residual resolution preserves the accepted coarse
span and compares a bounded nested prefix. No general superiority
or full-distribution accuracy improvement is claimed.


## Stage212 sparse moments and logarithmic pilots

Frozen Stage211 adaptive mode versus Stage212 exact and log opt-ins,
warm C++ kernels, one thread, alternating paired process CPU medians.
Historical six conditions use five repeats; external three and new
synthetic panels use three. The external splits are the same reused
held-out panels as Stage211, not a new independent real-data
accuracy panel. Selection settings were explored on historical and
training-only development splits; the 35% cutoff was chosen after
an initial 8192-row synthetic experiment with 70% cutoff showed
a substantial error increase. Final synthetic row scaling uses
nested training sets and a common independently held-out test block.

| Panel | Exact CPU / Stage211 | Log CPU / Stage211 | Exact RMSE ratio | Log RMSE ratio |
| --- | ---: | ---: | ---: | ---: |
| Historical 6, system BLAS | .855418 | .847096 | 1.0 | 1.0 |
| Historical 6, OpenBLAS | .870127 | .874330 | 1.0 | 1.0 |
| External 3, system BLAS | .876345 | .760526 | 1.0 | 1.005303 |
| External 3, OpenBLAS | .925850 | .808912 | 1.0 | 1.005303 |
| Row scaling 4, OpenBLAS | .914778 | .806977 | 1.0 | .999264 |
| Output scaling 4, OpenBLAS | .944096 | .711985 | 1.0 | 1.028701 |

Geometric ratios. Max exact prediction difference across these
panels 2.35e-11, relative RMSE differences below 2e-13. Not
universal equality on ties. All measured portable predictions and
prior v1 reader predictions agree with the fitted model within
the experiment's numerical tolerance. The external sampled branch
is used only on SARCOS: 44484 rows, 7630 search rows. OpenBLAS
Stage211/exact/log CPU .5650/.5575/.3673s, RMSE
2.157389/2.157389/2.191894 (log +1.5994%). System BLAS log CPU
ratio .55150. The other two external datasets retain full-row
structure selection; prior Parkinsons patient-disjoint failure
remains. No new GBDT comparison.

| Synthetic rows, d=12, K=7 | Search rows in log mode | Stage211 CPU s | Log CPU s | Stage211 RMSE | Log RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048 | 2048 | .0793 | .0665 | .514124 | .514124 |
| 8192 | 8192 | .1426 | .1254 | .480856 | .480856 |
| 32768 | 7200 | .3554 | .2786 | .437406 | .444436 |
| 65536 | 8192 | .6492 | .4767 | .420998 | .413120 |

Output-scaling experiment (32768 train, 2048 test, d=12, nested
2/8/32/64 synthetic targets, 7200 search rows):
log CPU ratios .688/.706/.747/.708; RMSE ratios approximately
1.0923/1.1148/.9598/.9582. Hence the worst log RMSE deterioration
in the panel is 11.5%, not uniform accuracy preservation. Both
modes remain experimental, default off.

Separate large sampled-only experiment (d=8, K=7, nested training
and common held-out synthetic data; three repeats for nonlinear
conditions). Stage211 adaptive is outside its size scope at
131072 and 262144, so do not report a speed ratio against it.

| Training rows | Search rows | Median total fit CPU s | Last-repeat structure CPU s | RMSE |
| --- | ---: | ---: | ---: | ---: |
| 65536 | 8192 | .41384 | .09971 | .348640 |
| 131072 | 9248 | .78561 | .09859 | .367602 |
| 262144 | 10368 | 1.43707 | .10670 | .335726 |

Structure time is nearly flat on these three runs, consistent with
a bounded logarithmic-size pilot, not an empirical proof of an
asymptotic rate. Total fit still increases. Separate 131072-row
linear rejection sanity check (single fit per route): sampled
reference fallback .28347s vs basic .55367s, RMSE .401964 vs
.401952. The sampled dictionary can differ on rejection.
Initial CSR sparse-matrix approach was slower at small n; not
retained. Native sparse moments and block reuse improve the exact
route modestly. Smaller pilot multipliers and earlier switching
were rejected due to accuracy loss. All final benchmark artifacts
and earlier trials are retained in the VM evidence directory.


## Stage213 informative discovery and shared shape statistics

Frozen Stage212 log mode compared with Stage213 shared (uniform
conditional discovery) and informative (variance-gated stratified
discovery). Same outer pilot, uniform inner fit/validation split,
single thread, warmed native kernels, paired alternating median
process CPU. Development trials used two seeds 21301/21302 on
three synthetic signal families (global nonlinear, localized
smooth interactions, heteroskedastic nonlinear; 2/8 outputs,
32768 train and 4096 held-out rows), plus the earlier training-only
real-data development splits. Final policy frozen before synthetic
confirmation seeds 21351/21352/21353 (18 conditions, two timing
repeats). Real external panels are reused Stage211/212 test splits,
three repeats on each dependency stack; not new independent
real-data evidence. All ratios below are geometric means.

| Panel | Shared RMSE / log | Informative RMSE / log | Shared CPU / log | Informative CPU / log |
| --- | ---: | ---: | ---: | ---: |
| Synthetic development 12, OpenBLAS | .878772 | .877973 | 1.004902 | 1.223070 |
| Real development 3, OpenBLAS | .962099 | .949589 | 1.147963 | 1.413341 |
| Synthetic confirmation 18, OpenBLAS | .899465 | .894937 | .980540 | 1.145278 |
| Reused external 3, OpenBLAS | .951121 | .946312 | 1.148288 | 1.460732 |
| Reused external 3, system BLAS | .951121 | .946312 | 1.057870 | 1.304476 |

Shared improves 17/18 new synthetic cases, informative also 17/18
(worst relative RMSE 1.019256 for informative). Informative vs
shared alone: synthetic confirmation RMSE .994966, CPU 1.168008;
external RMSE .994944, CPU 1.272096/1.233115 (OpenBLAS/system).
Thus most gains are from full-pool sparse shape moments and the
changed second-round discovery sample, not stratification alone.
There is no total-fit speedup claim for informative sampling.
In 36 synthetic confirmation screens the adaptive method uses
mean652.44 rows (range640..704), versus uniform768; mean proxy
variance ratio .949697, max .998458. In six external screens all
budgets640; mean proxy variance ratio .950294. These ratios are
computed from known finite-pool proxy variances, not repeated
sampling of actual prediction errors.

| Reused external / OpenBLAS | Stage212 log RMSE | Shared RMSE | Informative RMSE | Log CPU s | Shared CPU s | Informative CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Air pollution | 56.985858 | 57.457790 | 56.937879 | .1601 | .2055 | .3112 |
| Parkinsons | 20.110957 | 18.169357 | 18.599878 | .0924 | .1022 | .1256 |
| SARCOS | 2.191894 | 2.070321 | 2.010066 | .4256 | .4541 | .5024 |

Parkinsons still underperforms the original unenriched reference
(RMSE16.94) and prior HGB comparison (10.74); patient-disjoint
generalization problem remains. SARCOS is more accurate than the
Stage212 and Stage211 adaptive fits but remains worse than prior
HGB150 (RMSE1.4902). No new GBDT timing or accuracy comparison.

Reused Stage212 large synthetic row-scaling data (d=8, K=7,
seed21261, three repeats, common test block):

| Train n | Outer search rows | Log RMSE | Shared RMSE | Informative RMSE | Log CPU s | Shared CPU s | Informative CPU s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65536 | 8192 | .348640 | .344981 | .344117 | .3524 | .4724 | .3930 |
| 131072 | 9248 | .367602 | .348571 | .356042 | .7548 | .7779 | .7240 |
| 262144 | 10368 | .335726 | .355721 | .355993 | 1.3922 | 1.3814 | 1.1964 |

Informative screens use640/704 rows in each case. Last-repeat
structure CPU .14582/.17885/.18976s; total CPU includes all-row
fit, model widths differ. At the largest size informative RMSE
is about 6% worse than log; do not interpret speed differences
as preserving accuracy. This is only one reused scaling seed.
Earlier trials of raw residual oversampling, separate extra
reservoirs, recursive moment stratification and 384-row shortlist
re-ranking did not consistently outperform shared uniform sampling
at comparable cost. These are retained as external VM research
evidence, not additional shipped modes.


## Stage214 direct moments and compiled accepted dictionaries

Frozen Stage213 shared/informative baselines, same outer and inner
splits, warm native kernels, one thread, three alternating
repetitions and process CPU medians. Development tried 512/768
bucket sketches, no diagonal normalization, exact streamed full
Gram, fused support sketches, and 384-bucket variants on the
Stage213 development conditions only. Exact streamed Gram was
slower, and the smallest sketches were not consistently better.
Retained 768-bucket normalized fused sketch plus mixed-recipe
renderer (moment), and separate compiled arm (shared uniform
selection with the same renderer). New synthetic confirmation
seeds21451/21452/21453, global/local/heteroskedastic nonlinear
signals, 2/8 outputs, 32768 train and 4096 test, 18 cases, no
selection tuning on these seeds. External and scaling panels
reuse earlier Stage211/212/213 data and are not new independent
real-data evidence.

| Panel | Compiled CPU / shared | Moment CPU / shared | Moment RMSE / shared | Compiled CPU / informative | Moment CPU / informative | Moment RMSE / informative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| New synthetic 18, OpenBLAS | .726804 | .755216 | 1.002243 | .581959 | .604710 | 1.001560 |
| External 3, OpenBLAS | .835290 | .889296 | .993015 | .650044 | .692073 | .998061 |
| External 3, system BLAS | .903134 | .952213 | .993015 | .774550 | .816641 | .998061 |
| Reused large scaling 3, OpenBLAS | .563515 | .557463 | 1.001628 | .674421 | .667178 | .995151 |
| Reused output scaling 4, OpenBLAS | .768262 | .810016 | 1.002984 | .658831 | .694638 | .996465 |

Ratios are geometric means. Compiled RMSE is identical to shared
within numerical precision on all these cases; max absolute
prediction difference on external/synthetic confirmation <=4.55e-13.
Both new modes faster in every confirmation and external case than
the corresponding shared/informative baseline. Most speed gain is
from the mixed-recipe renderer, not approximate Schur selection
alone; compared with compiled, moment can be slower. New synthetic
moment worst relative RMSE1.101758 vs shared (heteroskedastic
2-output seed21451) and1.020389 vs informative. The average ratio
does not imply uniform precision preservation. In the 36 new
synthetic screens, 1249/2953 candidates reused contracted shape
statistics, no observed zero-sketch columns. External six screens
277/959 reused. Direct native accumulation handles the remainder.

| External / OpenBLAS | Shared RMSE | Informative RMSE | Moment RMSE | Informative CPU s | Compiled CPU s | Moment CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Air pollution | 57.457790 | 56.937879 | 57.478671 | .2714 | .1428 | .1505 |
| Parkinsons | 18.169357 | 18.599878 | 18.531909 | .1207 | .0900 | .0970 |
| SARCOS | 2.070321 | 2.010066 | 1.986857 | .4355 | .3048 | .3239 |

Parkinsons patient-disjoint evaluation still worse than original
unenriched reference (16.94) and previous HGB (10.74). SARCOS
still worse than prior HGB150 (1.4902). No new GBDT comparison.

| Reused large synthetic (d=8,K=7) | Outer pilot | Informative CPU s | Compiled CPU s | Moment CPU s | Informative RMSE | Moment RMSE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65536 | 8192 | .38940 | .26179 | .24214 | .344117 | .345651 |
| 131072 | 9248 | .61971 | .44142 | .45440 | .356042 | .354974 |
| 262144 | 10368 | 1.21974 | .78134 | .79445 | .355993 | .350332 |

Same outer pilots and 768-dimensional conditional sketches.
Moment structure CPU (last repetition) .09381/.10995/.11930s,
informative .14944/.17486/.18631s. This is one reused scaling seed,
not a general asymptotic or accuracy guarantee. At262144 the
moment RMSE remains worse than Stage212 log .335726. Reused
output panel (32768 rows,d=12,K=2/8/32/64): moment CPU ratios
vs informative .6224/.7070/.7568/.6991, RMSE ratios
.9979/1.0090/.9864/.9928 (rounded). Existing portable reader
and current reader parity verified in all measured conditions.
Both modes experimental and off by default.


## Stage215 exact moment reuse

Compare frozen Stage214 compiled and moment to their corresponding
Stage215 ledger arms with the same train/test partitions, outer
pilot, discovery policy and native kernels. Single thread, warm
kernels, alternating paired process-CPU medians. New synthetic
confirmation (seeds 21551/21552/21553, global/local/heteroskedastic
nonlinear, 2/8 outputs, 32768 train and 4096 test, 18 conditions,
three repetitions). Reused three real splits and three large
synthetic row counts use five repetitions on the reported stacks.
Development tested the complement ledger before adding active
response/normalization reuse; results below include the target
copy reduction as well, not an isolated estimate of one change.

| Panel | Ledger compiled CPU / Stage214 compiled | Ledger moment CPU / Stage214 moment |
| --- | ---: | ---: |
| New synthetic 18, OpenBLAS | .913026 | .905944 |
| External 3, OpenBLAS | .975762 | .947568 |
| External 3, system BLAS | .930200 | .933270 |
| Reused large scaling 3, OpenBLAS | .963419 | .966178 |

Geometric means. All18 new synthetic cases faster in both arms;
the moment arm faster in every external and large scaling case.
Compiled slightly slower on Parkinsons on both stacks. RMSE ratios
equal one to numerical precision for every measured case; largest
relative RMSE difference across confirmation/external/large panels
2.16e-13, absolute prediction difference 2.68e-10. No universal
bitwise parity or tied-score guarantee. Portable inference matches
the fitted predictions and the earlier portable reader.

| External/OpenBLAS | Stage214 moment CPU s | Stage215 moment CPU s | Moment RMSE | Pilot rows reused |
| --- | ---: | ---: | ---: | ---: |
| Air pollution | .171817 | .160064 | 57.478671 | 0 (full-row) |
| Parkinsons | .110510 | .108965 | 18.531909 | 0 (full-row) |
| SARCOS | .324969 | .301000 | 1.986857 | 7630 |

For SARCOS, the complement contains 36854 of 44484 rows; the
system BLAS moment CPU decreases .857765 to .757673 seconds.
No extra sampled ledger pass on air pollution/Parkinsons, which
already use exact inner/validation moments in Stage214. Prior
patient-disjoint and GBDT accuracy limitations are unchanged.

| Reused scaling (d=8,K=7) | Exact pilot rows reused | Complement rows | Stage214 moment CPU s | Stage215 moment CPU s | RMSE (both) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65536 | 8192 | 57344 | .285478 | .268949 | .345651 |
| 131072 | 9248 | 121824 | .444324 | .429484 | .354974 |
| 262144 | 10368 | 251776 | .791707 | .784134 | .350332 |

The savings diminish for fixed dimension as m/n decreases. The
large scaling panel is one reused synthetic seed, not evidence
of a new generalization or asymptotic accuracy guarantee. The
outer pilot remains logarithmic-size; no change to selected
dictionary caps or final objective. No new GBDT comparison.

Reused 2/8/32/64-output panel, 32768 rows, three repetitions:
ledger moment CPU ratios .909364/.898570/.912149/.932405
(geomean .913040), ledger compiled .914431/.912539/.949752/
1.012478 (geomean .946454). All RMSE values agree with each
corresponding Stage214 arm within numerical precision. The
64-output compiled arm is slightly slower.


## Stage216 support-overlap and nested coordinate evaluation

Frozen Stage215 moment baseline, single thread, warmed kernels,
alternating paired median process CPU. Initial row-cache CG (dense
or shared local support factors) and shared Krylov/within-family
preconditioning trials were slower: on 12 development synthetic
conditions, dense/grouped CG CPU ratios 1.855/2.235 and shared
Galerkin/matched CG/matched Galerkin ratios 1.859/2.759/2.438.
The exact objective was preserved, but repeated row passes
dominated. Forced sparse-overlap on the SARCOS development split
was also slower (1.083 vs .239s). Rejected row-cache methods are
retained only in VM development evidence. Final policy accumulates
overlap moments once and uses a structural gate, with separate
nested renderer control.

| Learned-dictionary panel | Fused CPU / Stage215 | Auto CPU / Stage215 | Auto overlap selected |
| --- | ---: | ---: | ---: |
| New synthetic 18, OpenBLAS | .904910 | .928585 | 0/18 |
| External 3, OpenBLAS | 1.028076 | 1.017874 | 0/3 |
| External 3, system BLAS | .993849 | .995459 | 0/3 |
| Reused large scaling 3, OpenBLAS | .855323 | .857816 | 0/3 |
| Reused output scaling 4, OpenBLAS | .913511 | .942562 | 0/4 |

Geometric ratios. New synthetic seeds21651/21652/21653, 32768 train
4096 test, global/local/heteroskedastic nonlinear, K=2/8, three
repeats. Reused external and large panels five repeats, K=2/8/32/64
panel three. Learned-dictionary predictions are identical in all
measured cases; both current and prior portable readers agree.
No new GBDT comparison or real-data generalization evidence.
External real panels show no reliable overall speedup, and prior
accuracy limitations remain. Auto gate rejects SARCOS; other
external cases are full-row. The normal final Gram remains on
these learned dictionaries. New synthetic gains are due to the
nested renderer, not sparse overlap. All18 new synthetic and all
large/output-scaling cases faster in both retained arms.
At262144 reused synthetic rows, Stage215 .7730s versus fused
.6449s and auto .6421s (RMSE .350332 unchanged), with identical
outer pilot.

Separately test frozen richer dictionaries using the existing
CERM recipe grammar, not the current structure-search policy.
Two new seeds21661/21662, 32768 rows, K=4, 2048 pilot rows,
3 repetitions, same dictionary and original ridge. Three axis
families, two tensor families, or their mixture; 16/32/64
directions per family, alternating coarse/fine 9/17 (axis) or
5/9 (tensor) grids. This is final-refit-only evidence; excludes
structure discovery and pilot ledger construction.

| Fixed dictionary, seed21661 | Original width | Reduced width (overlap) | Stage215 s | Fused s | Forced overlap CG s | Auto s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Axis16 | 49 | 49 | .04527 | .03192 | .04996 | .03229 |
| Axis32 | 97 | 52 | .07068 | .05959 | .04978 | .04839 |
| Axis64 | 193 | 52 | .11872 | .11056 | .05400 | .05096 |
| Tensor16 | 33 | 33 | .03319 | .02254 | .05245 | .02232 |
| Tensor32 | 65 | 65 | .04765 | .03669 | .05594 | .03616 |
| Tensor64 | 129 | 129 | .08268 | .07146 | .06692 | .06706 |
| Mixed16 | 81 | 81 | .05269 | .04290 | .08040 | .04303 |
| Mixed32 | 161 | 116 | .09345 | .08405 | .08751 | .07921 |
| Mixed64 | 321 | 180 | .19599 | .18700 | .10155 | .09251 |

Auto chooses overlap in five cases per seed (reduced direct for
axis32/64 and mixed32/64, CG for tensor64), and fused direct in
four. Both seeds' auto modes faster in all nine cases; geometric
CPU ratios .673104/.667389 vs Stage215, .817031/.811886 vs fused.
Forced CG converges in all18 cases but slower than Stage215 in
eight. Maximum prediction difference across both seeds and
all arms 7.81e-12; independent original-coordinate dense normal
equation residual max1.42e-8 for overlap,5.57e-9 for auto.
This is a conditional opportunity for richer local dictionaries,
not evidence that the current learned dictionaries already
exploit it.

Separate isolated Linux processes, one fit per arm, same fixed
mixed321 dictionary at131072 rows, K=4, pilot4096:
Stage215 .90256s peak179592 KiB; fused .85995s peak178392 KiB;
overlap CG .35230s peak165568 KiB; auto reduced direct .28429s
peak167032 KiB. Process peak RSS includes interpreter, data,
pilot and solver; no allocation-specific or general memory
guarantee. Atom map has214 atoms,15 possible supports per row,
27156 nonzero overlaps (~59.3% density), reduced width180.
Retained overlap operator arrays (excluding pilot, projection
solve and transient workspaces) total550312 bytes. The nonzero
cross-family blocks are not assumed absent. No comparison against
a materialized full population design; Stage215 already streams.
The memory/timing comparison is one isolated synthetic stress
case, not a representative real-data benchmark.


## Stage217 adaptive shared local spaces

Frozen Stage216 auto compared with Stage217 multi and compact.
Warm single-thread paired alternating process CPU medians.
Development used only seeds21301/21302 and the existing
training-only real development splits. Whole coarse-space
replacement, replacing only the second residual block, individual
patch ranking and exact full-patch preliminary moments were
rejected as slower or less accurate. The final policy compares
two nested resolutions using sparse diagonal/response moments,
restricted joint conditional sketches, exact prefix guards and
native sparse local complement statistics. Retained trial
snapshots permit reproduction of the non-shipped controls:
direction (up to two more Stage214-style residual-direction
rounds, 32 each, same total 64-column cap), and multi_dense
(identical multi search with Stage216 final solver instead of
the new local block accumulator). Equal caps do not mean equal
realized model widths or identical runtime. In development,
multi/compact/direction RMSE ratios on 12 synthetic cases
were .812328/.856583/.818032; CPU ratios
1.723253/1.338829/1.760643. Settings frozen before confirmation
seeds; no selection tuning on the following test results.

| Panel | Multi RMSE / Stage216 | Compact RMSE / Stage216 | Multi CPU / Stage216 | Compact CPU / Stage216 |
| --- | ---: | ---: | ---: | ---: |
| New synthetic18, OpenBLAS | .839196 | .890657 | 1.886084 | 1.448247 |
| New signal families6, OpenBLAS | .926924 | .948708 | 1.901799 | 1.460114 |
| Reused external3, OpenBLAS | .984166 | 1.044353 | 2.050450 | 1.501146 |
| Reused external3, system BLAS | .984166 | 1.044353 | 2.043044 | 1.483263 |
| Reused large scaling3 | .899255 | .931280 | 1.585425 | 1.403594 |
| Reused output scaling4 | .928206 | .962999 | 1.889533 | 1.440708 |

Geometric means, three timing repetitions per case. Synthetic18:
seeds21751/21752/21753, 32768 train,4096 test, 2/8 outputs and
global/local/heteroskedastic nonlinear signal families. Both modes
improved all18; mean accepted nodes59.78/28.67. Direction control
RMSE .828911, CPU1.978898 vs Stage216; multi RMSE1.012407 and
CPU .953098 vs direction. Thus the shared space does not establish
universal superiority to additional learned directions. The new
signal panel uses three seeds21781/21782/21783, 32768 rows,
8 outputs, compact piecewise-linear pair patches and high-frequency
oscillatory functions. Multi vs direction: patch RMSE .966580,
oscillation RMSE1.133466. All six better than Stage216, but the
direction control is better overall in that panel. Local support
provides a useful inductive bias for spatially localized signal;
globally oscillatory structures can favor learned directions.

| Reused external / OpenBLAS | Stage216 RMSE | Multi RMSE | Compact RMSE | Direction RMSE | Stage216 CPU s | Multi CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Air pollution | 57.478671 | 57.983992 | 58.453650 | 57.478671 | .13374 | .31438 |
| Parkinsons | 18.531909 | 18.231170 | 21.288983 | 17.724336 | .09208 | .20033 |
| SARCOS | 1.986857 | 1.908430 | 1.937175 | 1.932530 | .27964 | .47142 |

Air pollution worsens slightly; compact Parkinsons worsens
14.88% under patient-disjoint evaluation. Multi Parkinsons
remains worse than the original basic reference and previous
HGB (16.94/10.74). SARCOS improves 3.95% over Stage216 but
remains worse than previous HGB150 (1.4902). These are reused
real data splits, not new independent generalization evidence.
No new GBDT comparison.

| Reused large synthetic | Search rows | Stage216 RMSE | Multi RMSE | Compact RMSE | Stage216 CPU s | Multi CPU s | Multi dense CPU s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65536 | 8192 | .345651 | .316462 | .323951 | .20593 | .37291 | .46900 |
| 131072 | 9248 | .354974 | .317263 | .328615 | .36697 | .56797 | .76260 |
| 262144 | 10368 | .350332 | .311332 | .326130 | .64592 | .91839 | 1.0724 |

The native sparse-local accumulator preserves the exact expanded
dictionary objective and reduces total fit CPU relative to its
identical-search dense-refit control by 9.65% on synthetic18,
20.25% on large scaling3, and 4.48% on output scaling4
(geometric ratios .903472/.797464/.955191). The large panel
is one reused seed; at262144 the new local columns have
8.33% nonzeros on complement rows. SARCOS local density5.52%.
The added exploration still makes Stage217 slower than Stage216
overall. Both modes remain experimental and off by default.
The outer pilot is unchanged, not enlarged for precision.
Final cleanup removed rejected/control routes; replay of all
54 new synthetic cases (three retained arms) exactly preserved
RMSEs, accepted widths and patch histories from frozen trials.
The additional explicit same-dictionary sparse/dense prediction
audit covered 28 cases (new synthetic18, external3, large3,
output scaling4); maximum absolute prediction difference
7.18e-10. The portable representation and both readers
agreed with the respective fitted predictions.


## Stage218 unified function/space/resolution competition

Frozen Stage217 multi and Stage216 auto controls; paired
alternating warmed one-thread process CPU medians. Development
used only the prior training-only real splits and synthetic
seeds21301/21302. Initial exhaustive family-geometry
construction was expensive. Broad family screening and
lazy detailed sketches reduced it; the subsequent exact
fine-to-coarse restriction and cache gave identical
unified-arm RMSEs on all12 development synthetic cases.
Development lean/balanced RMSE ratios vs216 .817707/.779224,
CPU1.319308/1.956196, versus Stage217 multi .812328 and1.852942.
Fixed lean/balanced configurations before confirmation;
non-shipped intermediate and direction-only controls preserved
in the VM trial snapshot. Stage218's total new-column budgets
48/72 are lower than Stage217's original two direction blocks
plus up to64 extra local nodes; not equal model widths or
identical hypothesis classes.

| Panel | Lean RMSE /216 | Balanced RMSE /216 | Lean CPU /216 | Balanced CPU /216 | Lean RMSE /217 | Balanced RMSE /217 | Lean CPU /217 | Balanced CPU /217 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| New synthetic18 | .860744 | .831750 | 1.301673 | 1.934627 | .983700 | .950564 | .704131 | 1.046523 |
| New signal families6 | .824251 | .769992 | 1.325313 | 1.943145 | .974489 | .910340 | .717818 | 1.052449 |
| Reused external3 OpenBLAS | 1.123518 | .984730 | 1.310896 | 1.978645 | 1.141594 | 1.000573 | .650399 | .981701 |
| Reused external3 system BLAS | 1.123518 | .984730 | 1.218920 | 1.796117 | 1.141594 | 1.000573 | .590027 | .869423 |
| Reused large scaling3 | .906278 | .888648 | .995243 | 1.359798 | 1.007809 | .988205 | .646146 | .882828 |
| Reused output scaling4 | 1.085073 | .854304 | 1.129295 | 1.684910 | 1.169001 | .920382 | .620330 | .925533 |

Geometric ratios, three repeats. Fresh synthetic seeds
21851/21852/21853: 32768 train,4096 test,2/8 outputs, global,
localized and heteroskedastic nonlinear signals. Both retained
arms improve all18 vs216. Mean full widths 107.89/111.72,
vs Stage217 168.78. New signal seeds21881/21882/21883,
32768 rows,8 outputs, localized compact patches and oscillatory
signals, both arms improve all6 vs216. Balanced vs217
RMSE .910340, with patch1.000354 and oscillation .828426.
Real panels are reused splits, not new independent external
generalization evidence. Lean loses on all three real
datasets vs216; also worse on the larger-output panel.
Do not default to lean solely because it is faster.

| Reused external | Stage216 RMSE | Stage217 RMSE | Lean RMSE | Balanced RMSE | HGB150 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Air pollution | 57.478671 | 57.983992 | 58.079542 | 60.136193 | 59.255187 |
| Parkinsons | 18.531909 | 18.231170 | 24.487671 | 16.736644 | 10.738321 |
| SARCOS | 1.986857 | 1.908430 | 2.110390 | 2.007892 | 1.490198 |

Stage218 balanced improves patient-disjoint Parkinsons
relative to216/217 but remains far behind HGB. Air pollution
and SARCOS worsen relative to216. Separate single-repeat,
single-thread HGB150 comparison using independent heads,
max_leaf_nodes31, learning_rate.1,min_samples_leaf20,
l2_regularization1, no early stopping: balanced CPU
.3432/.2148/.4142s vs HGB1.6815/.8513/8.0829s respectively.
This is a narrow speed/accuracy comparison, not a tuned
GBDT sweep, CatBoost comparison or superiority claim.

| Reused large synthetic | Stage216 RMSE | Stage217 RMSE | Lean RMSE | Balanced RMSE | Stage216 CPU s | Stage217 CPU s | Lean CPU s | Balanced CPU s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65536 | .345651 | .316462 | .316308 | .311382 | .2034 | .3469 | .2366 | .3499 |
| 131072 | .354974 | .317263 | .315467 | .312564 | .3622 | .5523 | .3648 | .4699 |
| 262144 | .350332 | .311332 | .320652 | .309936 | .6423 | .9023 | .5404 | .7236 |

Same outer search rows8192/9248/10368. At262144 lean improves
both time and RMSE vs216, but is less accurate than217.
Balanced improves both time and RMSE vs217 on that case.
The large panel is one reused synthetic seed, not a
universal scaling guarantee. Balanced improves RMSE and CPU
vs217 in aggregate on K=2/8/32/64; lean trades away accuracy.

Policy-matched local-block ablation: separate source snapshot
disables only canonical patches in the mixed selector.
Identical family caps, round limits, max width and validation
policy; realized widths can differ. Three repeats on the
same frozen panels.

| Panel | Lean RMSE / dirs | Balanced RMSE / dirs | Lean CPU / dirs | Balanced CPU / dirs |
| --- | ---: | ---: | ---: | ---: |
| New synthetic18 | 1.017673 | 1.018604 | 1.078080 | 1.111532 |
| New signals6 | 1.004020 | .998144 | 1.115084 | 1.089130 |
| Reused external3 | 1.022640 | .982635 | 1.171584 | 1.105972 |

Lean wins13/18, balanced10/18 vs matched direction-only on
synthetic18, but worse geometric mean RMSE and CPU. Balanced
local6 slightly improves RMSE, at added cost. On real3 only
Parkinsons benefits substantially from the mixed balanced
selection. The benefit over Stage217 is not attributable
to local patches alone: the unified direction/resolution
search and smaller accepted width are important. These
results motivate better learned cost/information gating,
not a claim of general superiority of the mixed candidate
policy. The matched ablation replay exactly preserves all54
retained-mode RMSEs after trial-arm removal. All current/prior
portable predictions checked in the benchmark agree with
their respective fitted models within numerical tolerance.

### Stage227 research evidence

The frozen research wrapper was tested on Optdigits, Pendigits and
Satimage (12 additional within-dataset splits and three historically
reused official splits). Relative to Stage226, the former geometric
log-loss/fit CPU ratios were .8991/.7977; the latter .8996/.7059.
Three alternating fit repetitions per official dataset yielded a median
CPU ratio .7639. The research results are not an independent dataset
benchmark, do not imply superiority to tuned GBDTs, and are not a
guarantee of the packaged implementation's speed. The packaged route
adds class-coverage guards, a feasible gate projection, compiler-free
inference and portable state validation. FP32 distances can change
near-tie neighbor rankings. The donor/search cap alone is polylogarithmic
in row count; all-row basis construction and the final fit are not.
