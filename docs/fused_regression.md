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
`"cholesky"`, `"krylov"`, `"inverse_krylov"`, `"certified"`,
`"certified_fast"`, and `"certified_fast_krylov"`.
The Cholesky option evaluates the complete grid and uses repeated dense
Cholesky factorizations rather than a shared Householder reduction when a
bounded dense solve is available. It retains the residual checks and
spectral fallback. It can be faster with optimized BLAS; no universal
speed advantage is assumed. The default and historical sparse path remain
unchanged. A shared Lanczos basis covers all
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

The legacy Krylov modes use mathematical real-arithmetic bounds with
heuristic floating-point allowances. They are not machine-arithmetic
certificates. The separate verified mode below supplies outward binary64
enclosures, rather than relying on those allowances. The default full grid
remains the reference.

`kernel_backend="native"` optionally uses a C++ packed local-spline kernel
with symmetric train Gram evaluation and bounded row-parallel scheduling.
`native_threads` controls the kernel thread count. It falls back to NumPy
when the optional ABI extension is unavailable. The checked kernel also supports optional CPU-dispatched SIMD, described
below; no universal speed advantage is claimed.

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

### Outward binary64 screening

`solver="certified"` treats the packed binary64 univariate spline weights,
targets and penalties as exact dyadic real numbers and defines the tensor
table entries by their exact products. It independently checks the residual
and validation predictions using the known native local-table loop; a
floating-point Gram, Cholesky factorization or Krylov iterate is only a
proposal and is never itself trusted as a certificate.

The optional native ABI verifies the IEEE-754 binary64 environment, round-to-
nearest/ties-to-even, gradual underflow, and absence of detected fast-math or
extended-evaluation settings. The local-table loop fuses signed and absolute
dot products. Its forward term count is bounded by the sum of per-block
support capacities and its adjoint count by the number of rows. For a dot
of at most m terms, each contribution uses at most four multiplications
(including the triple-table factor of one half) and at most m additions.
Nonzero basis weights are checked to lie in [2^-200, 2], nonzero dot operands
in [2^-200, 2^120] in absolute value, and term counts at most 2^24.
Tiny vector intervals are widened outward, never rounded inward. Within
these budgets, a nonzero triple term has magnitude at least 2^-801 before
rounding; rounded terms and a possible contracted FMA product lie on a
dyadic lattice no finer than 2^-908. Thus cancellation cannot create a
nonzero subnormal, and the sum cannot overflow.

Writing u=2^-53 and k=m+8, the standard dot-product rounding inequality
gives gamma_k <= 2 k u. An absolute dot computed by the same loop gives a
lower estimate of the exact absolute sum up to the same relative error.
Consequently 8 k u times the computed absolute dot is a conservative
absolute radius for the signed result. All enclosing additions,
subtractions, products, divisions and pairwise reductions are rounded
outward with adjacent representable numbers; square-root endpoints are
checked by exact rational squaring. The interval residual is propagated
through the singular-value bound above, or the alpha-strong-convexity
primal bound. RMS row norms are enclosed using nonnegative elementary
symmetric products and the triangle/Jensen inequalities.

A candidate is excluded only if its lower endpoint is strictly above a
valid incumbent upper endpoint. Unavailable bounds become [0, infinity],
so they cannot authorize pruning; unsupported native environments and
out-of-budget weights fall back to full evaluation. A contradictory pair
of enclosures fails explicitly. Surviving dual candidates receive direct
solves. The diagnostic `winner_certified` is true only when the chosen
candidate's upper endpoint is strictly below every other grid candidate's
lower endpoint. Otherwise the surviving scores select the numerical
winner, without claiming strict exact separation.

The certificate is conditional on the checked native environment and
ordinary IEEE binary64 arithmetic in NumPy. It covers the exact represented
table problem, not the accuracy of knot fitting or upstream spline
evaluation, the final refit, floating-point prediction equivalence in all
environments, or a machine-checked proof of the compiler. Large sparse
and matrix-free candidates can now use the local-table primal certificate
subject to the same arithmetic and support budgets. The existing direct
and heuristic Krylov paths remain available.

### Faster verified dense search

The two optional fast certified modes share an inverted-index native
kernel. Each feature's right-hand nonzero state supports are indexed by
state, and each left row accumulates only matching postings. The original
nonnegative elementary-symmetric recurrence is unchanged. Every native
worker checks its binary64 arithmetic environment; the legacy kernel is
unmodified. Thread count is explicit and no BLAS implementation is
required for the certificate.

For canonical nonnegative spline supports with at most 12 features and
32 slots per row, nonzero weights in [2^-140, 2], the fast proof bounds
the nonnegative native Gram recurrence entrywise. Each term has at most
three univariate dot paths (at most slots+1 roundings per path), the
order-at-most-three recurrence (at most 2d+2 roundings per path), and a
final weighted sum. The conservative path budget k=8(d+slots+4)
dominates this count. Products of at most six nonzero weights and a
factor of one quarter stay normal, and sums do not overflow in this
budget. Positivity permits a relative gamma_k error bound even for
very sparse kernels.

A second budget requires nonzero stored Gram entries >=2^-600 and
<=2^30 and nonzero vector entries between 2^-200 and 2^120 in magnitude.
The independently checked native dense signed/absolute dot of m terms
encloses the exact Gram action with radius
8(m+k+8)u times the computed absolute dot, rounded outward. This
dominates both the entrywise Gram error and accumulation error; the
exponent budget prevents overflow and nonzero subnormal intermediate
products. Centering is enclosed explicitly, including the correction
for a nonzero mean of the supplied dual vector using an upper bound on
the exact Gram row sums. The resulting residual and validation score
intervals use the same singular-value inequality as the local-table
certificate. If a fast Gram certificate cannot be constructed, the
local-table certificate is attempted instead. An unavailable individual
bound cannot prune.

`certified_fast` computes Cholesky proposals for all dual penalties,
then certifies score separation. Sufficiently narrow independent
intervals avoid duplicating the BLAS residual check; loose or missing
intervals and factorization failures use the ordinary guarded solver.
The width threshold is only a computational policy, not a condition
that authorizes pruning. If a strict winner is not certified and any
duplicate checks were skipped, a guarded full-grid fit determines the
numerical result. Diagnostics distinguish `certified_excluded_after_solve`
from `certified_pruned`: this mode does not claim to save factorizations
for already solved candidates.

`certified_fast_krylov` retains the shared inverse-shift path, so
strict interval separation can genuinely avoid individual direct solves.
Both fast paths use the implicit native adjoint in the selected dual
refit, avoiding the final explicit CSR, and retain coefficient-table
prediction. The certified objective remains the exact represented
training-side validation problem, not the final refit or upstream spline
calculation. Both modes are research-only, with no default promotion.
Timing depends on BLAS, CPU load and requested threads. A fast full-grid
certificate is not evidence that every split or the Krylov path will
complete in less than one second.

### Certified large matrix-free search and refit

With a certified solver and `large_solver="matrix_free"`, each available
shared-Krylov coefficient proposal is independently certified against the
exact represented training/validation problem. The local-table primal
residual bound is valid for any approximate coefficient vector, not only
a converged solution. An incumbent upper bound from a completed candidate
can therefore eliminate a strictly worse shift before its CG/LSQR
refinement. If the proposal interval is unavailable or overlaps the
incumbent, ordinary residual-checked iteration proceeds. The final score
interval is intersected with any earlier interval for that same shift.
A contradiction raises an explicit error. Already-solved sparse LSQR
candidates also receive primal intervals, but do not claim skipped solves.

Native matrix-free operators share their packed univariate basis with
the verifier instead of duplicating training/validation storage. Neither
the full tensor design nor a dense Gram is needed. The coefficient and
residual work vectors are O(n+p), aside from stored local bases and the
existing bounded Krylov workspace. `matrix_free_certified_pruned` counts
shifts excluded before refinement, whereas
`matrix_free_certified_intervals` counts available proposal/refined bounds
and may count two intervals per candidate. The full-grid winner can be
strictly certified only when its upper bound is below every other lower
bound, including sparse candidates.

If the selected final refit uses the matrix-free path,
`refit_certificate_` records an outward upper bound on the exact normal
residual, the coefficient L2 error (residual norm divided by alpha),
and the intercept absolute error. The intercept bound adds the error in
the reported intercept relative to the exact optimal intercept for its
own coefficients, and the training RMS row norm times the coefficient
error. This is an error enclosure, not a claim of an exact refit.
Unsupported arithmetic environments or coefficient/weight exponent
budgets yield unavailable bounds and no pruning. The upstream spline
evaluation remains outside the proof.

### CPU-dispatched SIMD

On GCC/Clang x86 builds, isolated AVX2 target functions accelerate the
checked inverted Gram's nonnegative polynomial recurrence and the
verified signed/absolute dense dot. The main library retains its baseline
ISA. Runtime CPU feature detection selects four binary64 lanes when
supported; other architectures, compilers, CPUs, or older libraries
without the optional entry points use scalar native code. The recurrence
preserves the per-entry operation order. The dense dot uses four
independent sums, a pairwise horizontal reduction, and a scalar tail.
Its longest multiplication/addition path is bounded by m+8 for m
terms, so the existing conservative rounding envelope covers this
reassociation. The checked native rounding environment is still
required. No fast-math or compiler-wide ISA requirement is introduced.
The matrix-free fused normal product remains scalar: an explicit gather
variant was slower in the VM pilot and was not retained.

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
