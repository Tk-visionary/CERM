# Default regression: fused residual V2

`CERMRegressor` now uses CERM's fused residual regression V2 procedure by default.
`CERMFusedRegressor` remains available as an explicit compatibility name for the
same fused family. The historical finite-state Ridge estimator is preserved as
`CERMRidgeRegressor`.

```python
from cerm import CERMRegressor, CERMRidgeRegressor

model = CERMRegressor().fit(X_train, y_train)
prediction = model.predict(X_test)

legacy = CERMRidgeRegressor().fit(X_train, y_train)
```

This is a deliberate default change. Fused V2 is not just an unconditional
nonlinear correction: it contains the historical finite-state mean baseline and
can select `current_mean` when the residual correction does not earn promotion.
The previous Ridge estimator remains available for exact compatibility,
controlled comparisons, and legacy deployment workflows.

## Why there is no `regression_strategy` switch

The two engines do not assign the same meaning to their capacity parameters. The
historical Ridge estimator uses a broader finite-state vocabulary such as
`max_interactions`, `reg_lambda`, presets, subsampling, and column sampling. The
validated fused V2 configuration instead uses a residual-distribution candidate
bank centered on `max_features=24`, `max_interaction_features=12`, and
`max_pairs=4`.

Putting both engines behind one constructor would make several parameters valid
only for one strategy or silently reinterpret the same name. CERM therefore
uses explicit estimator identities:

- `CERMRegressor`: default fused residual V2;
- `CERMFusedRegressor`: compatibility name for fused residual V2;
- `CERMRidgeRegressor`: historical finite-state Ridge.

## Public defaults

| Parameter | Default | Meaning |
|---|---:|---|
| `n_bins` | 10 | Residual-survival threshold bins used by V2. |
| `max_bins` | 16 | Maximum nested resolution for the baseline/shared large-sample representation. |
| `max_features` | 24 | Feature cap for the baseline/shared large-sample candidate bank. |
| `max_interaction_features` | 12 | Retained features admitted to shared large-sample pair ranking. |
| `max_pairs` | 4 | Maximum shared-pair prefix considered by the large-sample fused branch. |

These controls are not global knobs for every internal V2 branch. When
`fit_diagnostics_["selection_mode"] == "small_n_crossfit_raw"`, the raw
correction keeps its separately validated 4/8/16 multi-resolution layout and
internal raw-pair cap. Those small-sample settings remain fixed implementation
details.

The remaining constructor arguments configure random state and the regression
typed-DataFrame contract. `embedding_features` is retained as a reserved slot
for regression-family compatibility, but non-empty embedding configuration is
explicitly rejected until the regression adapter has a real embedding
transformation contract. Numeric, categorical, and missing-value DataFrame
columns are supported.

## HPO and search layers

```python
from cerm import CERMRegressor, get_resource_params, get_search_params, get_tunable_params

get_tunable_params(CERMRegressor())
# {
#   "n_bins": 10,
#   "max_bins": 16,
#   "max_features": 24,
#   "max_interaction_features": 12,
#   "max_pairs": 4,
# }

get_search_params(CERMRegressor())
# {}

get_resource_params(CERMRegressor())
# {}
```

The empty search/resource views are intentional. The V2 candidate family and promotion gate are internal details. Experimental
statistical and execution controls documented below are intentionally outside
the recommended HPO and resource parameter views until broader validation.

For legacy Ridge HPO, construct `CERMRidgeRegressor` and use its historical
parameter surface.

## Internal validation contract

Target-dependent categorical adapters are trained inside each internal selection
partition. Validation rows use only that partition's fitted adapter. The final
adapter and baseline are refitted on all supplied training rows.

The small-sample raw branch is selected with an unscaled out-of-fold
correction, the same rule deployed by the final model. For the large-sample
branch the held-out rows are split into a calibration subset (scale estimation)
and an evaluation subset (candidate selection). These internal selection
scores are not estimates of generalization on an independent external test set.
If residual thresholds collapse, the finite-state mean remains available.
Optimizer convergence is recorded separately from finite-solution availability.

## Typed input and sample weights

`fit(X, y, sample_weight=None)` accepts dense numeric arrays and pandas
DataFrames with the regression categorical/missing adapter. A fitted DataFrame
schema is checked at prediction time. Portable fused export/load preserves
JSON-native DataFrame column labels such as integer labels rather than coercing
them to strings. `get_feature_names_out()` returns the adapted feature names.

Sample weights reach baseline regression, threshold fitting,
validation/candidate selection, residual correction, small-N cross-fit
promotion, final fitting, and the large-N shared encoder and unary/pair MI
ranking.

The nested representation has an explicit two-part weight contract:

- `None` and exact all-one weights use the historical unweighted representation;
- zero-weight rows contribute no representation mass;
- non-negative integer weights use frequency semantics, matching explicit row duplication for weighted quantiles and finite-state MI at a fixed training set/structure;
- positive non-integer real weights use midpoint weighted-ECDF quantiles and weighted contingency mass.

Whole-estimator row-duplication equivalence is not promised because adaptive
splits can place duplicate copies differently and regularized objectives treat
total weight as statistical mass.

## Persistence and deployment

`CERMRegressor` exposes the fused contracts directly:

- `save` / `load` for Python persistence;
- `export` for the portable fused semantic program;
- `PortableFusedRegressionProgram.load(...)` for portable inference;
- `compile_native` for the platform-specific native predictor;
- `CompiledFusedRegressionProgram` as the returned native wrapper.

`CERMRidgeRegressor` preserves the historical Ridge persistence, semantic, and
native contracts through the previous implementation.

## Compatibility status

This default switch is intentionally made while CERM remains pre-stable. Code
that requires the former `CERMRegressor` behavior should migrate explicitly to
`CERMRidgeRegressor`. `CERMFusedRegressor` remains available so existing opt-in
fused code continues to work.

The next validation gate is not required to expose fused regression—the default
is now fused V2—but to characterize the external quality/cost tail and determine
where users may still prefer `CERMRidgeRegressor`.

## Experimental distribution and resolution controls

`monotone_survival=True` applies equal-weight isotonic projection to the
residual survival probabilities at their fitted thresholds before integration.
It guarantees a non-increasing sequence at those thresholds, not calibration
or a constrained training likelihood. Python, semantic export, and native
code use the same projection semantics. Projected heads export fused IR v2 so
older readers reject them instead of silently ignoring the projection. The current-mean branch has no fitted
residual distribution; its historical zero-valued survival output is not a
calibrated distribution.

`adaptive_state_resolution=True` chooses a 4/8/16 cap separately for each
numeric feature in the large-sample shared residual branch. It scores
training-partition average mutual information across residual thresholds with
a BIC-style state-count penalty. Nominal/direct states are not coarsened.
This changes the statistical representation, not an exact compiler rewrite.
It does not change the baseline or small-sample raw branch. Both controls are
opt-in pending independent, task-wise quality and cost validation.

## Experimental efficient training backends

`training_backend="reference"` retains the historical candidate objective and
exhaustive finite-state pair ranking. `"efficient"` uses certified screening
for unweighted ordered threshold labels, an integer state-code bank with
logical candidate views, chunked loss/gradient evaluation, and warm starts on
shared encoded coordinates. `"native"` additionally uses an optional C++
ABI-v2 state-code loss/gradient kernel and falls back to Python if unavailable.

For finite states A, B and binary threshold target Y the pair-ranking gain is

```text
G(A,B;Y) = min(H(Y|A), H(Y|B)) - H(Y|A,B).
```

One ordinal contingency histogram per pair provides all binary threshold
counts, avoiding a separate row scan per threshold. Concavity of binary
entropy gives a piecewise-linear lower bound on conditional entropy using
32 equally spaced rational knots (symmetry reduces the stored grid to 17).
Subtracting this lower bound from the marginal conditional-entropy upper bound
gives a certified upper bound on the gain. Ambiguous candidates refine the
bound with detailed count-log enclosures.

The count-log kernel encloses c*log(c) using correctly rounded Decimal log
values and outward-rounded fixed-point integers. All subsequent bounds use
integer operations with an explicit overflow guard. Strict separation of
the selected lower endpoints from all rejected upper endpoints certifies
top-k **membership** for the mathematical mean MI criterion. The selected
pairs use the historical floating-point ordering; this is not a guarantee
of bitwise equality of all floating-point rankings. At ambiguous boundaries,
for nonuniform weights, non-ordinal targets, or outside the integer and
histogram budgets, the implementation falls back to the historical exhaustive
ranking and does not claim a certificate.

For the shared residual branch, the efficient/native backends no longer
construct the maximal CSR bank or candidate CSR training designs. Selected
code columns share the integer bank; forward evaluation gathers fitted
state coefficients and the adjoint reduces by state coordinate. Native
evaluation accumulates per row without a dense row-by-threshold temporary.
The Python evaluator bounds temporary gather workspace by row chunks.
The Ridge baseline, small-sample raw branch, dense threshold labels, and
the existing prediction/portable export contracts are unchanged. The
experimental modes are not bitwise model-preserving in general; optimizer
tolerances and accumulation order can change selection.

## Research-only interpolated state model

The internal `InterpolatedStateRegressor` prototype explores a continuous
extension of finite-state tables: nonnegative spline basis weights sum to
one on each feature, and low-order tensor products interpolate interaction
tables. Training-only validation chooses the knot resolution, spline degree,
interaction order and ridge penalty. Full validation of every architecture and all four ridge penalties is the
default selection policy. Optional residual-bounded screening can exclude
candidates only when their lower score bound is strictly above an incumbent
upper bound.

The optimized training path shares fitted univariate spline bases and
lower-order tensor blocks. It chooses the smaller centered primal or dual
ridge system (bounded to 2,000 coordinates). For dual candidates, it computes
the Gram and validation cross-Gram directly from per-feature spline inner
products: the order-k interaction kernel is the elementary symmetric
polynomial of degree k in the feature kernels, with the square of the
table's interaction weight. The descending-order recurrence avoids explicit
pair/triple feature matrices during selection. The selected model still
refits and stores the same explicit coefficient tables for prediction.

Short ridge paths use Cholesky; longer paths on larger dense systems share
one symmetric Householder tridiagonal reduction and solve the shifted band
systems. Numerical residual checks guard the solves, with Cholesky and
spectral fallbacks. When neither coordinate dimension fits the dense
budget, the historical sparse LSQR path is used. The statistical objective
and search grid are unchanged; floating-point accumulation and solver
tolerances can still affect exact ties or previously approximate LSQR
solutions. The bounded dense kernel is not an out-of-core algorithm.

This is not an exported estimator or a supported fused IR branch. The pilot
supports finite numeric matrices with at most 12 features, caps the interaction
order, and does not expose sample weights or native inference. Further cost,
calibration, external quality and deployment validation is required. Research
benchmark scripts and raw results stay outside the package repository in
accordance with the benchmark policy.


### Experimental shifted and matrix-free solvers

The internal interpolated estimator accepts `solver="direct"` (default),
`"krylov"`, and `"inverse_krylov"`. A shared Lanczos basis covers all
positive diagonal shifts. For the inverse variant, one Cholesky factorization
of G+sI is reused for the operator B=(G+sI)^(-1); the shifted systems become
(I+(alpha-s)B)x=Bb. The shift is the geometric mean of the smallest and
largest candidate penalties. Actual residuals, not only projected residuals,
are measured. The small basis is reorthogonalized.

For centered training design A and a dual iterate x, write
r=b-(AA^T+alpha I)x. The error in the primal coefficient is bounded by

```text
||w - w*||_2 <= ||r||_2 / (2 sqrt(alpha)).
```

This follows from maximizing sigma/(sigma^2+alpha) over nonnegative singular
values. Multiplying by the RMS centered validation-row norm bounds the change
in validation RMSE. A second cross-Gram Frobenius bound may be tighter. Only
strictly separated score intervals allow pruning. Ambiguous candidates,
breakdown, and nonfinite bounds fall back to the direct solver. Primal
incumbents use a corresponding alpha-strong-convexity residual bound.

These are mathematical real-arithmetic certificates with conservative
floating-point allowances in the implementation, not a fully verified
directed-rounding certificate of spline evaluation, BLAS, or every hardware
architecture. The default full grid remains the reference.

`kernel_backend="native"` optionally uses a C++ packed local-spline kernel
with symmetric train Gram evaluation and bounded row-parallel scheduling.
`native_threads` controls the kernel thread count. It falls back to NumPy
when the optional ABI extension is unavailable. No explicit architecture-
specific SIMD implementation or guarantee of a speedup is claimed.

For training partitions where both the row and coefficient dimensions
exceed the dense limit, `large_solver="matrix_free"` avoids the maximal
tensor matrix and dense normal/Gram matrices. Local support products supply
forward and adjoint operations and, in native mode, a fused normal product
using a single row's temporary coordinates and weights. A centered normal
operator shares a bounded Krylov basis (32 MiB cap); preconditioned CG uses
a diagonal computed from squared spline supports. LSQR on an implicit
centered design is the final fallback. Actual normal residuals are checked
and unacceptable solutions fail explicitly. The selected large model is
refit and predicted through implicit table operations. The historical
explicit sparse LSQR option remains available and may be considerably faster
when the tensor matrix fits memory.

### Research-only adaptive gate

The internal `AdaptiveInterpolatedRegressor` compares ordinary CERM and
the interpolated model on a separate training-side holdout; both candidate
fits use the identical gate-training rows. Promotion requires both a minimum
relative validation RMSE reduction and a positive paired squared-loss margin
after subtracting a configurable multiple of its standard error. The chosen
family is refit on the complete supplied training set. Small, constant-target
or out-of-budget numeric inputs retain the ordinary estimator; interpolation
solver failures also fall back. This is a conservative selection heuristic,
not a distribution-free risk guarantee, and the additional fitting cost must
be counted. No public estimator, serialized IR or default deployment behavior
changes.
