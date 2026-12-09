# Changelog

## Unreleased

- Add opt-in Stage227 multiclass probability mixtures with bounded donor
  exploration, mixed-precision head optimization, native multiresolution
  posterior evaluation and compiler-free portable inference. Existing
  default and estimator signatures unchanged. New mixture state requires
  a current portable reader; transformed donor rows and labels are stored.


- Add experimental unified residual direction, local-space and
  resolution competition, with exact fine-to-coarse support
  moments, bounded reusable geometry, and exact sparse-local
  complement refits. Lean and balanced remain opt-in; neither
  is a universal accuracy or speed improvement. No public API
  or portable-format change.

- Add experimental adaptive shared spatial spline blocks with
  two-resolution support moments, joint conditional block selection,
  and exact sparse-local/dense-parent complement fitting. Multi
  and compact prioritize additional representation capacity rather
  than promising a universal time reduction. Default and portable
  v1 remain unchanged.

- Add experimental shared-support knot-overlap final solves with
  exact right-space compression, pilot-preconditioned iterative
  optimization and a conservative structural gate; fuse nested
  coordinate search and selected recipe evaluation for direct
  complement fitting. Default and portable v1 remain unchanged.

- Add experimental exact accepted-dictionary moment ledgers, reusing
  pilot normal equations in a complement-only full-data refit and
  recycling unsketched residual response moments. Defaults and
  portable v1 are unchanged.

- Add experimental direct multi-output candidate moments with
  fused sparse-support shape/sketch statistics and a shared native
  mixed-dictionary renderer. A separate compiled arm preserves the
  Stage213 shared selection policy. Default estimator and portable
  v1 are unchanged.

- Add experimental full-inner-pool sparse residual shape statistics
  and optional variance-gated stratified multi-output discovery,
  retaining the outer logarithmic pilot and exact full-data fit.
  Adaptive discovery can reduce sketch size but may increase fit
  time or change accuracy. Default and portable v1 are unchanged.

- Add experimental exact sparse spline statistics and shared
  multi-output Gram/factor reuse, plus a separate logarithmic-size
  structure pilot with full-data streamed quadratic refit. Default
  estimator and portable v1 remain unchanged.

- Add experimental multi-output quadratic profile moments, reusing
  inner Gram and response blocks for validation and full refit.
  Optional residual-driven finer spline enrichment with an incremental
  holdout guard. Default model and portable v1 are unchanged.

- Add experimental multiclass contrast Newton-PCG with a shared
  feature Gram and exact coupled softmax Hessian actions, and separate
  validation-gated adaptive ridge/local span synthesis. Reuse existing
  portable v1 instructions and omit unused zero-coefficient centers.
  The original default path remains unchanged.

- Add experimental feature-space preconditioned Huber, joint softmax
  and multilabel coefficient optimization, preserving the original
  loss and ridge objective. Separately opt in to guarded loss-adapted
  tensor enrichment for Huber and multi-output squared regression.
  Current public signatures and portable v1 are unchanged.

- Add optional bandwidth-preserving SIMD local-moment sharing
  across neighbor counts and separate experimental shared metric
  tree/query-to-local-solve fusion. Both off by default.

- Add opt-in Stage207 full-view regression design reuse, binary
  curvature-factor reuse and locally compiled weighted Gram/PCG
  kernels with optimized-BLAS dispatch. Independently opt in to
  experimental approximate residual-view screening; this changes
  candidate selection and is not an accuracy-preserving guarantee.

- Add experimental opt-in C++17 fused training kernels for primitive
  recipes, split statistics, weighted Hessian buffer assembly, local
  neighbor candidate banks and histogram/view screening; share binary
  histogram residual and curvature terms. Preserve portable v1 and
  compiler-free fallback.

- **Breaking alpha migration:** remove the legacy finite-state, fused,
  ridge/generalized/multi-task and previous perturbation engine implementations,
  historical constructor/configuration APIs, native platform-wheel pipeline
  and their dedicated tests and documentation. Retain the two primary
  structured estimators, their structured compatibility names, and portable v1.
  Old model artifacts require the historical source environment; retrain
  to use the current engine.

- Add versioned data-only structured export and load_portable inference
  for all current tasks and calibrated distributions, including known
  predictor terms. Provide a reproducible inference-only runtime zip
  without training/legacy implementations or native compilation.

- Support known regression offsets and Poisson exposure with exact
  target/weight transformations, including prediction, scoring and
  residual distribution calibration.

- Extend residual calibration to multi-output squared regression with
  shared conditional strata, marginal CDFs and maximum-score simultaneous
  intervals. Add weighted reference distributions and known-covariate-shift
  importance conformal calibration with a query-specific infinity atom.

- Support wide dense inputs through bounded supervised marginal screening
  and optional omitted-feature residual projections; preserve the <=64
  adapted-feature path.
- Add scalar held-out residual calibration, conditional empirical CDF,
  residual survival, quantiles and split-conformal prediction intervals.

- Make the structured engine the default CERMRegressor and CERMClassifier.
  The former default classes retain their original module identity under
  cerm.legacy; advanced historical keywords require the explicit legacy import.
- Add reference weighted objectives across tasks and train-only numeric
  missing/categorical adaptation, preserving the finite numeric unit-weight path.
- Narrow the primary export surface and consolidate docs. Preserve the full
  historical documentation in the Stage199 Git snapshot and keep license notices.
- Repair NumPy compatibility; separate reproducible reference and latest CI.

- Extend the opt-in structured regressors/classifiers to generalized losses,
  multiclass, multilabel and multi-output squared regression via shared-basis
  reference heads. Retain original scalar squared and binary routes.

- Share private structured squared/logistic loss contracts, coefficient solvers,
  active-space linear algebra and regional moment elimination. Preserve
  Stage182/188/191 selection and public estimator behavior.

- Add opt-in `CERMStructuredRegressor` (Stage182) and
  `CERMAdaptiveClassifier` (Stage186/188 and Stage191 histogram correction).
- Share structured basis compilation, conditional statistics and optional
  native kernels with portable NumPy/SciPy fallbacks. Retain fixed-basis
  and logistic-perturbation binary strategies.
- Preserve existing estimator defaults, typed-input and export contracts.

- Add a separate alpha `CERMAdaptiveRegressor` with a jointly fitted spline
  and projection backbone, gated donor correction, optional progressive local
  refinement, and private optional native kernels with Python fallback.
- Preserve the existing fused `CERMRegressor` API and default.
- Add fitted-state persistence and numeric input validation for the new family.

## 1.0.1a1

Development alpha following the initial public snapshot. A source version bump
does not itself publish a new distribution to PyPI. The public estimator defaults
remain unchanged; experimental options are not promoted by this update.

### Reliability and correctness

- Validate contained export paths, required artifact digests and sizes, nested
  manifests and permitted native symbols. Treat native libraries and joblib as
  trusted-code artifacts, not authenticated interchange.
- Normalize invalid numeric parameters, remove committed backup sources, and
  improve package hygiene.
- Use selection-partition-local adapters for fused regression, separate
  correction-scale calibration from validation selection, match the deployed
  small-sample gate, and fall back for degenerate residual heads.
- Guard residual optimization and record solver diagnostics.

### Experimental statistical and computational improvements

- Add optional monotone residual survival and adaptive numeric state resolution.
- Add optional certified ordinal pair ranking, implicit state-code objectives,
  shared-coordinate warm starts and native residual training.
- Add a private interpolated-state research estimator and adaptive gate, with
  shifted Ridge solvers, implicit tensor kernels, guarded binary64 score
  certificates, large matrix-free refit error bounds and dispatched AVX2
  kernels. These are not new public estimator or deployment contracts.
- Document certificate assumptions and fallbacks; no universal performance or
  cross-platform numerical-certification claim is made.

### Documentation and validation

- Correct estimator, parameter, persistence and task documentation; separate
  private research notes from the public regression guide.
- Check the live public API inventory, execute Python documentation examples,
  syntax-check shell snippets, and connect mathematical guarantees to tests.
- Explain model equations, optimization objectives and guarantee boundaries.
- Replace an overly strict shared-native parity test threshold with a small
  floating-point tolerance (four binary64 epsilons) plus class-label parity;
  the reference/native prediction algorithms are unchanged.


## 1.0.0a1

Initial public repository snapshot for CERM 1.0.0a1. PyPI publication is a separate release step.

- Publish the distribution as `CERM` while keeping the Python import package `cerm`.
- Use the canonical GitHub repository `Tk-visionary/CERM` and PyPI Trusted Publishing.
- License the public release under the Apache License 2.0 (`Apache-2.0`).
- Provide scikit-learn-compatible classification, regression, generalized regression,
  multilabel, and multi-output estimator surfaces.
- Make fused residual V2 the ordinary top-level `CERMRegressor` implementation after
  maturing its typed-input, sample-weight, semantic-export, portable, and native-runtime
  contracts. Preserve the former finite-state Ridge regressor explicitly as
  `CERMRidgeRegressor`; keep `CERMFusedRegressor` as a compatibility name for the fused
  family.
- Keep the default fused regression capacity separate from Ridge-only parameter
  vocabulary instead of adding an ambiguous `regression_strategy` switch.
- Expose finite-state model inspection through model summaries and structure tables.
- Keep semantic fitting, optimized prediction, export, and native compilation as
  explicit separate stages.
- Keep research-scale experiments, OpenML audits, preregistrations, and external
  benchmark tooling in a separate research workspace so the library repository stays
  focused on package code, tests, documentation, examples, and release engineering.
- Keep unpromoted research mechanisms explicit and opt-in; promoted fused regression V2
  is the intentional exception reflected in the ordinary regression estimator.
- Ship the cleaned public documentation, release metadata, multi-platform CI,
  estimator checks, wheel/sdist verification, and installed-wheel smoke tests.
- Preserve the pre-public CERM development and reconstruction record privately for
  provenance and audit, while starting the public repository from a clean snapshot.

## Pre-public development history

Versions before `1.0.0a1` were internal research and release-preparation builds and
were not part of the public PyPI release line. Their detailed changelog, restoration
record, benchmark notes, patches, and research workspace are retained privately for
provenance and audit rather than published as part of the clean public repository
history.
