# Current limitations

## Statistical scope

- Binary classification is the most extensively tested reference path; the package remains alpha.
- Multiclass defaults to independent one-vs-rest heads. Experimental shared mode supports OVR, joint multinomial, and conservative blended heads. A 38-task external fixed-holdout suite found no guarded `auto` loss versus shared OVR, but this is not a universal safety guarantee and `auto` still exceeded its median fit-cost promotion gate.
- Multilabel supports independent or shared-representation binary heads, but both assume conditionally independent labels and do not model label correlations.
- Multi-output regression defaults to independent heads. The experimental PC1-guided shared and spectral shared-subspace representations may miss output-specific structure and remain opt-in.
- Ordinary regression uses fused residual V2 with a finite-state Ridge mean baseline; the historical Ridge-only estimator is available as CERMRidgeRegressor. Huber, single/multi-quantile, Poisson, Gamma, and Tweedie heads are experimental; generalized-head native and pickle-free export are not yet implemented.
- Regression, generalized regression, and supported classification paths accept sample_weight. Shared classification, weighted calibration, target-aware typed binary preprocessing, and other combinations retain the explicit restrictions described below. Fixed-structure frequency weights and complete adaptive-fit replication have different contracts.
- No learning-to-rank or censored time-to-event survival estimator is provided. Fused regression's residual survival values are a different contract; the mean-only branch has no fitted residual distribution.
- Cross-fitted intercept/affine calibration is available but remains optional.
  It increases fit time and has only a four-task repeated-CV pilot so far.
- Cross-fitted block selection is experimental and not the default.
- Residual-Newton category quotients require broader real-data validation.

## Input scope

- Public input is dense ndarray or pandas DataFrame.
- Sparse scipy matrices are rejected explicitly.
- Integer-coded categories require explicit `categorical_features`; automatic
  detection uses pandas dtypes.
- Numeric ndarray missing values are rejected. Missing-state learning currently
  requires a DataFrame.
- Categorical missing behavior is exact for identity states; ordered and Newton
  quotients still use their own reserved missing state.

## Systems scope

- Native compilation requires a working C++ compiler.
- Compiled shared libraries are reloadable through `CompiledProgram.load`, but
  remain architecture- and operating-system-specific.
- Common numeric/categorical compiled program v2 and compiled bundle v2
  packages are pickle-free. Embedding adapters and unsupported custom Python
  category objects fall back to trusted-joblib v1 packages.
- Binary semantic export v2 and task bundle export v1/v2 verify artifacts but
  do not yet reconstruct a complete portable binary estimator.
- Historical Ridge regression export v3 can be reconstructed for inference with
  `PortableRegressionProgram` from JSON/NPZ alone. Fused regression has its own
  `PortableFusedRegressionProgram` format and native mean predictor, without
  compiled-package save/load.
- Autotuning results are not persisted by model hash and CPU target.
- Most learning internals remain in `_internal`; they need gradual promotion to
  first-class package modules.

- The exact binary solver fast path uses sklearn's private vendored LIBLINEAR
  ABI and falls back to the public estimator when the ABI is unavailable.
- The binary LIBLINEAR C path shares a design plan but not solver iterates.
  This restriction does not describe the opt-in fused residual warm starts
  or research-only interpolation ridge paths.

## Training cache scope

- `NewtonHistogramCache` accelerates repeated L2/ranking queries after one
  state-histogram build.
- The cache is integrated with the estimator but not yet consumed
  automatically by GridSearchCV or an official equal-budget HPO driver.
- Retaining a training cache increases fitted-object memory and may preserve
  aggregate target statistics; it is disabled by default.

## Search limitations

`CERMSearchCV` accepts only `CERMClassifier`. It groups candidates by all
non-cache parameters and applies its cache prefilter only to eligible groups:
effective ranking must be `newton`, `residual_newton`, or
`newton_prefilter_mi`, and sufficient candidates must vary in the configured
cache-compatible dimensions (`ranking_l2`, `pair_feature_limit`, or
`max_interaction_features`). Other groups are retained. The proxy can exclude
the exhaustive CV winner; it is not a safe-screening certificate. Retained
candidates receive full CV scores. Set `cache_prefilter=False` to disable
proxy pruning, subject to the full-fit budget.

The experimental `ranking_kind="diversified"` pair bank combines a bounded
mutual-information pool with a cross-fitted residual-Newton pool. It is
deliberately excluded from search-cache prefiltering and from all defaults
until broader held-out evidence clears the quality and fit-cost gates.

`preset="balanced"` is an empirically validated candidate-family
reduction, not an algebraically exact TrainingGraph rewrite. It preserves the
pair-feature budget but removes the 4-block, 24-block, and strong cell-
shrinkage primary branches. The default remains `full_exact`. The
`aggressive` profile also caps pair features at 20 and is not recommended as a
general default because validation exposed material task-level risk tails.


## Resource-plan limitations

- `FitResourcePlan` is a conservative structural estimate. It is not a measured
  peak-RSS trace and may over- or under-estimate allocator, BLAS, compiler, or
  multiprocessing overhead on a particular machine.
- The classifier's default resource limits reject predicted expensive work before fit. They do
  not silently reduce `max_interaction_features`, block budgets, folds, or candidates.
  Callers may explicitly change the limits or policy.
- Pair and directed block exploration remains superlinear in the effective
  feature budget. Adaptive exact top-k ranking bounds candidate-object memory at
  high dimension, but it does not avoid histogram evaluation for every eligible
  pair.
- The adapted DataFrame matrix is no longer retained after fit, but the current
  public adapter still creates a transient dense float64 matrix. Very wide,
  sparse, or million-row workloads need a future sparse/chunked `AdaptedBatch`.
- `CERMSearchCV.max_full_cv_fits` counts retained candidates times CV splits. It
  does not yet estimate wall time, worker duplication, or nested outer-CV work.
- Exact kNN embedding is guarded by a distance-evaluation budget, but remains a
  high-cost option with near-quadratic scaling.

## Reduced scaling settings

`max_bins < 16`, `subsample < 1`, and `colsample < 1` are explicit model or
selection-space reductions. They are not certified safe-screening passes and
can change the selected model. The classifier and historical Ridge family keep full-data settings
as defaults and record active reductions in diagnostics. The current
`max_bins` values are restricted to 4, 8, and 16.

Parallelism is available for cross-fit, KNN, search jobs, and shared output-head fits, but nested outer
and inner parallelism can oversubscribe CPU threads.


## Weighting boundary

Binary, OVR multiclass and independent multilabel classifiers accept sample
weights subject to the binary restrictions. Weights participate in feature and
pair statistics, validation risk, conditional-block gains and final heads on
the supported paths. The shared nested finite-state engine has integer
frequency semantics and weighted real-mass primitives; this is not a guarantee
of row-replication equivalence for an entire adaptive estimator. In particular,
zero-weight rows, typed adapters, splits and regularization must be handled
according to their own contracts. Shared multiclass/multilabel, weighted
cross-fitted selection, weighted calibration, and target-aware typed binary
preprocessing with weights are explicitly unsupported. See
[task support](tasks.md) and [fused regression](fused_regression.md) for
estimator-specific details. Experimental multi-output shared-subspace
regression is unweighted.

## Generalized representation and experimental training

For generalized regression, `representation_mode="auto"` retains the
finite-state validation search; `"linear"` restricts the model to a linear
projection, without the main/pair candidate validation. It is not an
unconditional exact acceleration. Generalized heads support joblib
persistence but not portable/native deployment.

The fused residual family's optional monotone survival projection, adaptive
state resolution, and efficient/native training are distinct from exact
prediction-program optimization. Certified pair screening has a restricted
unweighted ordinal-label contract; it falls back to exhaustive ranking in
unsupported cases. It does not remove every pair histogram or the dense input
adapter. See [fused regression](fused_regression.md).

The interpolated-state estimator and adaptive ordinary/interpolated gate are
private research implementations, not public estimators. They do not supply
a public sparse, streaming, GPU, or out-of-core input API. Their certified
selection concerns an exact represented finite grid, not external predictive
risk, upstream spline accuracy, or universal machine arithmetic. Large
matrix-free refinement and additional validation can cost more time than
explicit sparse training. See [interpolation implementation notes](interpolation.md).
