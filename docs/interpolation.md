# Private interpolation implementation notes

This page documents internal source-level research implementations, not
the public estimator API or a release benchmark. They are not available
through a mode of `CERMRegressor`, do not have public persistence/IR
guarantees, and may change without notice. Raw benchmark data and external
comparisons stay in the separate research workspace.

## Interpolated state model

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


## Experimental shifted and matrix-free solvers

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

## Outward binary64 screening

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

## Faster verified dense search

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

## Certified large matrix-free search and refit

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

## Adaptive certified matrix-free search

The private interpolated estimator additionally accepts
`large_solver="adaptive_matrix_free"` with one of the certified solver
modes. The existing dense limit and candidate grid are unchanged; this
option only replaces the large matrix-free path. For example, the
research configuration uses `solver="certified_fast"`,
`kernel_backend="native"`, and `krylov_steps=96`. No public estimator
default is changed.

For the centered training design D, let c be the centered response and
V = B - 1 mu^T the validation design centered by the training mean mu.
The smaller system is selected: the primal shifted normal equation
when p <= n, otherwise the dual shifted Gram equation. The large design and complete Gram are not materialized without
a bounded proposal-cache allowance.
The dual proposal x maps to w = D^T x. Its residual r_d satisfies
the exact-arithmetic bound

    ||w-w*|| <= ||r_d||/(2 sqrt(alpha)).

The primal residual bound remains ||r_p||/alpha. The validation RMS
row norm is bounded by both the earlier triangle estimate and the
centered trace identity

    mean_i ||B_i-mu||^2
      = mean_i ||B_i||^2 - 2 mean_i B_i^T mu + ||mu||^2.

For a proposal with validation residual d and coefficient error at most
epsilon, any nonzero represented direction v gives

    RMSE(w*) >= max(0, (v^T d - ||V^T v|| epsilon) /
                       (sqrt(m) ||v||)).

This follows from Cauchy-Schwarz, the adjoint identity and the coefficient
error bound. The algorithm uses a represented midpoint of the interval
for d as v, rather than treating an approximate residual as exact.
All relevant dots, centering corrections, norms, numerator and positive
denominator are enclosed using the existing outward binary64 verifier.
The lower bound is intersected with the ordinary centered residual
interval; contradictory intervals abort the attempted selection. When the ordinary outward lower endpoint already strictly
exceeds the incumbent upper endpoint, the additional directional adjoint
calculation is unnecessary and is skipped.

The shared, unpreconditioned Krylov projection provides proposals across
all positive shifts. Candidate refinement starts with larger alpha.
For a dual system, a small deterministic landmark kernel supplies a
Nyström spectral preconditioner; the rank is capped at 128 and reduced
using a 32 MiB conservative tall-array allowance. This allowance is
not a bound on peak RSS or library workspaces. Primal refinement uses
a diagonal preconditioner. Approximate spectral decompositions and PCG
iterates are untrusted, and only a fresh outward interval can authorize
elimination. Standard preconditioning is applied after the shared path,
not assumed to preserve shift invariance.

Every 32 selection refinement iterations, or at an earlier stopping
checkpoint, the solver
intersects the candidate's score interval with its previous interval.
A candidate is excluded only if its lower endpoint strictly exceeds
an already available upper endpoint. A small interval width is a
heuristic for ending refinement, not a winner certificate. After a
bounded dual refinement, a difficult shift may switch to primal PCG
using the latest mapped coefficients; unavailable or unresolved
certificates take the legacy residual-checked CG/LSQR route, whose
proposal is also independently certified when possible.

If any adaptive group was used, the complete finite grid must contain
a strictly separated winner (smallest finite upper endpoint strictly
below every other lower endpoint). Approximate survivor scores do not
decide an unresolved comparison. On overlap, missing certificates or
contradictory adaptive enclosures, the estimator repeats the numerical
grid with the ordinary direct/Matrix-free path and reports
`fallback_full_grid`. The attempted intervals and counters remain in
`adaptive_attempt_`. The fallback can be slower and is not reported as
a certified winner. In a successful adaptive search, selection rows
can hold approximate validation scores; the exact represented score
is enclosed in `certificate_bounds_`.

Final full-data refit is separate from selection. A selected large
model is polished by the same implicit system, checking the actual
composed primal normal residual, with the legacy solver as fallback.
A separate `refit_certificate_` is attempted under the original local
table budgets. Selection certification is not a certificate of the
upstream spline calculations, external predictive risk, or final refit.

Diagnostics distinguish adaptive groups, checkpoint intervals,
`adaptive_refinement_steps`, `adaptive_fallbacks`, and
`adaptive_pruned_before_fallback`. The last counter means that a
candidate avoids the legacy refinement, not that it avoided all PCG
iterations. Landmark storage and dense primal candidates can make peak
RSS larger than an explicit sparse baseline. Small regularization,
nearly tied candidates, unsupported arithmetic, and difficult spectra
may substantially increase the runtime. These modes remain private
research implementations; broad large-grid and platform qualification
are outstanding.

## Bounded proposal cache and owned dense primal solves

The adaptive matrix-free implementation can retain a row-prefix CSR cache
with a 2 MiB default internal payload budget. It counts the packed local
support products before allocating, expands only the selected prefix in
row chunks, and stores float64 coefficients, int32 column indices and
int32 row offsets. The prefix may cover every row if the complete CSR
fits the allowance. Remaining rows share views of the original packed
basis rather than duplicating it. Forward, adjoint and normal products
combine the cached and implicit contributions. The cache is used for
numerical proposals only: independently verified bounds still operate
on the original local supports, so changes in product rounding and
accumulation order cannot authorize elimination. Allocation failures,
unavailable native operators or an insufficient cache budget use the
uncached operator. The final refit also reconstructs the coefficients
and intercept and checks the actual normal residual with the original
operator, not the cached arithmetic.

The recorded `cached_rows` and `partial_csr_bytes` describe retained
row count and cache payload, including allocated capacity. The budget
does not include the original local basis, temporary expansion arrays,
Krylov vectors, the landmark factor, Python object overhead, library
workspaces or process RSS. The landmark preconditioner reuses the
original packed basis and copies only its selected landmark rows.

For the adaptive search's dense primal candidates with at least 384
coefficients, an owned Fortran-order centered Gram is assembled in
bounded column panels. A single shift uses in-place Cholesky; multiple
shifts reuse a symmetric tridiagonal reduction, applying stored
Householder reflectors without building an explicit orthogonal matrix.
The original sparse design independently checks the actual normal
residual. The existing dense solver is the fallback if the owned solve
fails. This reduces dense-array duplication; it does not guarantee
a fixed process memory bound or bitwise equality of numerical proposals.
The existing dense dimension threshold and full candidate grid are
unchanged.

## CPU-dispatched SIMD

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

## Research-only adaptive gate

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
