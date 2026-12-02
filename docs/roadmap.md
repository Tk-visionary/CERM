# Roadmap

This is a development roadmap, not a release certification or a schedule.
The repository version may remain unchanged while a source checkout contains
unreleased work. Research evidence and promotion decisions are tracked
separately under the [benchmark policy](benchmarking.md).

## Implemented foundations and their boundaries

| Area | Current implementation | Remaining boundary |
|---|---|---|
| Regression | Fused residual V2 is the default; Ridge remains an explicit alternative. | Independent quality/cost-tail evaluation. |
| Weighted tasks | Regression, binary, OVR multiclass and independent multilabel paths support weights with task-specific restrictions. | Shared weighted classification and unsupported adapter/calibration combinations. |
| Deployment | Versioned binary, bundle, Ridge and fused artifacts; supported native paths. | Generalized heads, multi-output regression and interpolation do not have full portable/native contracts. |
| Classifier scaling | Preflight budgets, stage diagnostics, bounded exact ranking memory, cached search proxy. | Quadratic exploration and peak-RSS calibration; proxy is not certified exhaustive equivalence. |
| Fused residual training | Optional certified pair ranking, implicit code-bank objectives, warm starts and native kernels. | Weighted/unsupported ranking falls back; baseline/raw paths and dense threshold labels remain. |
| Private interpolation | Implicit spline kernels, shifted solvers, guarded binary64 screening, matrix-free training/refit bounds, adaptive primal/dual selection with direction-aware certificates, and CPU-dispatched SIMD. | Research-only; large-grid evaluation, runtime and portability remain open. |

See [limitations](limitations.md), [fused regression](fused_regression.md),
and [interpolation implementation notes](interpolation.md) for the precise
scope of these implementations.

## P0: statistical evidence

1. Freeze independent heterogeneous classification and regression benchmark
   suites with immutable task identifiers, splits and tuning budgets.
2. Compare against established tabular learners under equal wall-clock or
   explicitly reported HPO budgets, with calibration, failure tails, latency,
   memory and artifact sizes.
3. Audit high-cardinality typed categories and distribution-head calibration,
   including degenerate targets and small samples.
4. Validate experimental shared multiclass/multilabel, generalized heads,
   adaptive state resolution and interpolation before any further default
   changes. Include negative results and the extra cost of selection gates.

## P0: training architecture

1. Qualify adaptive matrix-free convergence and pre-refinement certificates
   across larger, heterogeneous full architecture grids. Reduce small-shift
   refinement and landmark memory; qualify the bounded Partial CSR proposal
   cache and owned-Gram solves on larger grids, and compare hierarchical
   preconditioners under explicit memory/time budgets.
2. Reduce interpolation and adaptive-gate fit costs without using external
   test labels for model selection; extend independent validation.
3. Extend supported fused pair screening to nonuniform weights and broader
   candidates, and evaluate segmented/implicit representations for the
   baseline, raw branch and classifier.
4. Develop true warm-start LIBLINEAR C paths; current classifier design
   sharing is not an iterative warm start.
5. Calibrate resource budgets against measured peak RSS and CPU thread
   allocation; add sparse/chunked input contracts only with explicit tests.
6. Extend cache-aware classifier search, maintaining full-CV scores for
   retained candidates and identifying any quality loss from proxy filtering.

## P1: Python and deployment contracts

1. Extend weighted classification to currently rejected combinations without
   silently dropping weights.
2. Develop portable/native generalized and multi-output regression heads and
   interpolation IR only after their statistical contracts are stable.
3. Improve stable semantic-package loading, schema validation and artifact
   compatibility; treat checksums as integrity, not publisher authentication.
4. Promote internal learners behind stable protocols where justified.
5. Persist autotuning by model hash, CPU, compiler and flags.
6. Validate optimized/native error bounds across supported platforms,
   including scalar fallbacks for optional SIMD.
7. Investigate mixed int8/int16 allocation, compact pair representations and
   measured hardware cost profiles.

## Promotion and release gates

A change from experimental to default requires a documented task-wise
quality and resource comparison, a stable fallback, supported deployment
parity where applicable, estimator/package checks, and a reproducible
research record. A pilot on a few datasets is not a general promotion
result. Run the full supported-platform CI matrix before a release; see
[release checklist](release_checklist.md). No unimplemented or untested
roadmap item is a public API commitment.
