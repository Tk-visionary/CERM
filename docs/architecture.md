# Structured architecture and algorithms

The primary engine separates input adaptation, function representation,
loss definitions and coefficient optimization. The structured engine is the sole training implementation.

## Input representation

The adapter passes finite numeric input through unchanged. It learns
training medians for missing numeric entries and an indicator when
missingness was observed. A categorical column has at most 16
frequency-ranked levels plus other and missing states. No target encoding
or inference-time fitting is used.

For more than 64 adapted features, Stage201 screens every column on
a training pilot of at most 1024 rows. It uses blocked standardized
linear, absolute-value and sign-feature moments against standardized
targets (at most 16 output sketch columns). Keep at most 48 direct axes,
with a smaller budget at small n. Up to four ridge residual projections
from omitted axes may be added after a pilot holdout improvement check.
The projection gate is heuristic: marginal selection and target
standardization have already used the pilot labels. The downstream
structure-selection holdout is not independent of the preceding
supervised screen. Outer evaluation must keep its test rows separate.

The original-dimensional screen costs O(m d K) moment operations
plus O(d log d) ordering for fixed K <= 16 and pilot m <= 1024.
The optional residual ridge uses bounded LSQR iterations and does
not form a d-by-d Gram. Skip it if the dense omitted pilot would
exceed eight million entries. Inference uses all adapted columns for
accepted projections, in bounded row blocks. The dense input adapter
still requires O(n d) storage/work at minimum. Neither exhaustive
original-dimensional interaction search nor lossless reduction is
claimed. Tables of width at most 64 preserve their previous path.

## Scalar squared regression: Stage182

The engine selects global and regional functions (raw/rank, hinges,
spline and interaction shapes). It uses normal-equation statistics and
Schur elimination for disjoint regions. For root Gram H and local blocks
D_j, the effective root system subtracts C_j D_j^-1 C_j^T, with
regularization included in the blocks. Nested linear hats share their
sufficient moments across resolutions. The adaptive growth uses a fixed
inner holdout and bounded search budgets.

Residual correction selects a small bank of metric views and local
mean/linear neighbor smoothers. The final coefficient solve combines
ordinary squared loss and a sampled-origin leave-one-out residual
correction criterion. Training donors are retained. Exact neighbor
queries have a worst-case quadratic cost, despite sampled screening.
This is not a formal quasi-linear bound for regression.

## Binary classification: Stage186/188/191

The optimized initial compiler reuses the structured dictionary and
Gram statistics. Bernoulli negative log likelihood fits the coefficients.
The adaptive Newton method solves the current Hessian system using
matrix-vector products, reusable SPD preconditioners, Cholesky fallback
and an actual-objective line search.

The fixed strategy stops after the initial dictionary. Logistic uses
conditional spline perturbation and joint head refits. Histogram
(default) screens one- and two-axis bin functions using residual and
curvature sums. It solves a small ridge-plus-adjacent-bin-roughness
Newton system and accepts corrections only when guarded inner
validation improves. The final selected representation is refit on
the supplied training data. These selection rules are heuristics.

## Shared reference heads: Stage199 and weighted Stage200

All additional loss/output families, and nonuniform weighted scalar
fits, use one shared structured Recipes dictionary. A standardized
ridge pilot screens bounded hinge and quadratic candidates by
aggregate residual signal across outputs (up to 32 additional
functions, 1024 pilot rows). The final coefficient matrix is p by K.
For log-link regression log1p(y) is a representation surrogate only.

For a design A, score F=A B and diagonal penalty Lambda, the objective
is the sum of per-observation losses plus the quadratic coefficient
penalty. The weighted path uses sum_i w_i loss_i plus the same
penalty. Zero-weight rows are excluded from preprocessing and fitting.
Unit weights retain the original optimized path. Nonuniform weights
affect ridge pilot, candidate score, actual objective and derivatives;
rank transforms on positive-weight rows are not weighted quantiles.

The private Loss protocol specifies value, pointwise contributions,
initialization and response mapping. SmoothScalarLoss additionally
specifies negative gradient and diagonal curvature. The vector
DifferentiableLoss interface provides exact negative gradients.
Squared loss uses shared Gram; Logistic/GLM use adaptive Newton.
Softmax uses exact coupled first derivatives via L-BFGS, not an
independent-diagonal approximation to its curvature. Quantile ADMM
uses exact asymmetric soft-thresholding (thresholds scaled by weights),
primal/dual residual checks and a shared Gram across quantiles.

This is a functional reference implementation, not full loss-aware
hierarchical growth for all tasks. Iteration limits can produce a
finite approximate result and ConvergenceWarning. The full loss
gradient, convergence diagnostics and independent solver comparisons
are covered by tests.

## Computational scope

The binary histogram route uses bounded-width row statistics and
sorting-related preprocessing; at fixed dimension, active width
and search/iteration budget it avoids pairwise donor search. Active
Gram construction and factorization still scale with width. Neither
a uniform polylogarithmic bound in dimension/width nor universal
generalization improvement is established. See [benchmarks](benchmarking.md).


## Conditional residual distribution and intervals (Stage201)

For a fitted scalar regression model, use independent held-out calibration
observations. Split them randomly into reference and conformal subsets.
The reference subset selects at most one conditioning axis from the
point prediction and all adapted features (including axes discarded by
wide point-model screening). Signed residuals and log absolute residuals
score quantile-cut strata. At most 1024 reference rows screen axes;
the full reference subset estimates residual distributions. Require at
least 12 observations in each selected stratum, penalize extra strata
and axis search, and fall back to a global empirical distribution when
the signal is insufficient.

For group g, mix the global and group empirical signed-residual CDFs
with local weight n_g/(n_g+16). This yields a monotone, normalized
discrete CDF; inverse quantiles use its exact empirical support. Add the
point prediction to residual quantiles. For log-link models, clip
response-scale quantiles/intervals at zero; residual survival
itself remains on the signed residual scale.

For coverage c, take reference-distribution quantiles at (1-c)/2
and (1+c)/2 as group-specific base bounds L_g,U_g. Let s_g be a
positive reference scale (floored interquartile range). On the separate
conformal rows, compute max(L_g-r, r-U_g, 0)/s_g. With m conformal rows,
inflate both bounds by s_g times the ceil((m+1)c)-th smallest score.
Use an infinite correction when the requested rank exceeds m.
Under exchangeability of conformal and test observations, conditional
on point-model training and reference data, the rank argument gives
at least c marginal coverage for each fixed requested coverage.
It is not a guarantee of conditional coverage, a confidence interval
for the mean, or a guarantee that the empirical CDF is calibrated.
Do not tune the point model or select calibration choices on these
same conformal/test outcomes.


## Shared multi-output and weighted calibration (Stage202)

The Stage201 scalar, unweighted reference route is preserved exactly.
For vector responses and nonuniform reference weights, the new
VectorResidualDistribution uses a single reference partition shared
across outputs. Candidate axes include all adapted features and each
point-prediction column. Residual and log-absolute-residual signals are
standardized per output; average their weighted explained variation
when choosing a split. This avoids choosing an axis solely because one
target has large physical units. Weighted quantile cuts and a minimum
effective group size of 12 guard the reference search. A group with
weights w has effective count (sum w)^2 / sum(w^2); shrinkage toward
the global weighted ECDF uses effective count / (effective count + 16).
Zero reference weights contribute no empirical mass. CDFs use sorted
positive-weight support and cumulative mass, and quantiles invert
the exact empirical mixture. These are marginal empirical distributions,
not a consistent estimator of an arbitrary multivariate conditional law.

For each reference stratum g and output j, take marginal bounds
L_gj,U_gj and positive scale s_gj as in Stage201. Compute on a separate
conformal row i the vector of scores

    S_ij = max(L_gj - r_ij, r_ij - U_gj, 0) / s_gj.

With independent exchangeable conformal/test rows, calibrating each
score column at rank ceil((m+1)c) provides marginal coverage c for
that output. For simultaneous coverage, replace the vector score
by max_j S_ij and calibrate that one scalar rank, then inflate each
output by the same rank value times its own s_gj. The event that the
maximum score is below the calibrated value is exactly the event that
all outputs lie in the rectangle. This uses paired residual rows and
does not assume independent outputs. Bonferroni correction is a
separate valid but possibly more conservative construction.

Arbitrary sample weights default to the **reference** mode: they
affect only the reference distribution and its score function, not
the conformal ranks. The reference weight choice must not use the
conformal or test outcomes/rows. No covariate-shift coverage guarantee
follows merely from weighting the reference distribution. The scalar
uniform-reference optimization tests constancy only on reference rows.

**Importance mode** implements weighted split conformal under known
covariate shift. Suppose the conformal rows are iid from source P,
the test row is independent from target Q, Q_X is absolutely
continuous with respect to P_X, Q(Y|X)=P(Y|X), and w(X)=dQ_X/dP_X is
known up to a common positive factor. Conditional on the independent
point-model and reference fit, replace the unweighted score rank by
the c-quantile of the measure with masses proportional to w(X_i) on
each conformal score S_i and w(x) on positive infinity. Equivalently,
select the smallest score whose cumulative calibration weight is at
least c * (sum_i w(X_i) + w(x)); if none exists, use infinity.
This applies to either a marginal output score or the maximum score.
The resulting guarantee is target-population marginal coverage (or
whole-vector marginal coverage for the maximum score) under these
assumptions, not coverage conditional on a test feature vector or the
realized calibration sample. Zero calibration mass yields infinity.
Density-ratio estimation, arbitrary weighting for survey/dependence
designs and estimated-ratio coverage bounds are not implemented.

Reference: Tibshirani, Barber, Candes and Ramdas (2019),
[Conformal Prediction Under Covariate Shift](https://proceedings.neurips.cc/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html).


## Known predictor terms (Stage203)

An offset is a fixed additive term, not a trainable feature. Identity-link
losses use adjusted target y-o before supervised representation selection
and coefficient fitting. Squared multi-output permits one offset per row
or a matrix per row/output. Multi-quantile heads share one row offset.

For a log link, the total predictor is eta=f(x)+o+log(e), where exposure
e is supported for Poisson only. Set s=exp(o+log(e)) (unit exposure when
omitted). For Tweedie half-deviance of power p in [1,2],

    D_p(y,s*mu) = s**(2-p) * D_p(y/s,mu).

Thus train with y/s and effective weight w*s**(2-p), preserving the
same diagonal coefficient penalty and original objective up to
target-only constants. Poisson (p=1) multiplies weights by s;
Gamma (p=2) leaves weights unchanged. This is not equal weighting
of rates. Apply the transformation before wide feature screening,
weighted pilot statistics and head fitting. As in other weighted
routes, effective nonuniform weights select the reference engine.
For identity squared loss the original unweighted optimized route
remains available on adjusted targets. No-metadata and neutral-metadata
paths preserve prior predictions. Finite positive scales and
representable targets and weights are required in floating point.

At prediction, add the new offset/log exposure to the raw score before
the inverse link (the existing exp range safeguard is retained).
Do not multiply a previously clipped rate by exposure. Neither old
metadata arrays nor learned offset coefficients are required for
inference. All calibration and distribution calls forward the known
terms to the fitted point prediction, so residuals are in the total
response units. Exchangeability or known density-ratio assumptions must
include the full observed metadata. Exposure changes do not by
themselves define how residual distributions should scale. Conditional
strata still use adapted features and point predictions; this is not
a distribution-specific count likelihood for residual calibration.


## Frozen portable inference (Stage204)

The portable file is a canonical JSON object with four fields:
format ("cerm.structured.portable"), version (integer 1), sha256
(hex digest of the canonical state object), and state. Arrays use a
fixed tag, shape and base64 little-endian bytes (float64, int64,
boolean); primitive label arrays are stored explicitly. JSON keys
are sorted, compact separators and ASCII escaping are used, and
nonfinite floating-point values are rejected. No Python object graph,
module/class name resolution, eval, pickle, or executable program
appears in the data. A 512 MiB file/array limit and structural checks
reject unsupported formats and malformed states. These are defensive
checks, not a resource sandbox for adversarial inputs.

The exporter retains only the fitted input adapter, optional wide
projection, quantile knots, selected recipes, routing cuts, coefficients,
link/crossing rule, class labels and binary histogram corrections. For
a regional residual smoother, retain donor coordinates in each selected
metric view, final standardized donor residuals, clip scale, and the
parameters of any learned metric. The training targets, full design
matrix, Gram statistics, RNG, optimizer and validation search state are
not serialized. Exact neighbor inference still requires donor geometry,
so this format is not a privacy mechanism or a fixed-size model.

The runtime evaluates the versioned root/local recipe instruction set,
the same disjoint route, the same ordered coefficients and correction
functions, and the same inverse link. Local ridge interpolation uses
the same SciPy KD-tree and NumPy linear algebra as the fitted model.
No training, recipe discovery or native compilation is performed.
All supported recipe evaluation opcodes are checked against the
training evaluator. Shared distribution prediction methods are reused,
and calibrated empirical support/CDF tables, paired calibration
residuals and optional density-ratio weights are preserved, not recomputed
from training data. Importance intervals still require query weights.

An optional source-generated runtime.zip contains the explicit
18-file Python inference dependency closure and license notices.
It can run separately from the training package with NumPy, SciPy,
pandas and threadpoolctl. The standard CERM package defers importing
its estimators until requested, so load_portable does not load sklearn.
Floating-point library/platform differences and nearest-neighbor ties
can affect results; same-stack exact replay is tested, cross-stack
agreement is numerical rather than a bitwise cross-platform guarantee.


## Fused native training kernels (Stage206)

Opt-in CERM_FUSED_CPP=1 keeps the same candidate sets, ridge penalties,
validation policy and loss. It replaces selected memory-bound operations:

- Primitive recipe evaluation writes directly into the final design.
  Complex recipes continue to use the original evaluator.
- Conditional split statistics evaluate a tile of 64 primitive recipes
  per row, compute signed and squared terms, and accumulate disjoint
  bins then prefix them. A precomputed row/axis bin index is shared
  across recipe tiles. No pilot A, A*A or A*r matrix is materialized
  on this path. The original dense BLAS fallback resolves near ties.
  The final candidate-by-recipe moment tables are still allocated.
- Weighted Hessian setup writes the scaled design directly into a
  column-major SYRK input buffer, avoiding the additional full-sized
  temporary. The numerical BLAS product and Newton/PCG solver remain
  unchanged.
- Local linear candidate banks gather donor differences once per
  query for d=3..12, using per-query scratch for normalized weights,
  centered Gram and cross moments and a small Cholesky solve. Preserve
  each candidate's original k-dependent bandwidth and ridge; neighbor
  indices still come from SciPy's existing KD-tree path. Other shapes
  retain the established implementation.
- Batched histogram moments share quantized columns and avoid candidate
  ID vectors. Fold-based regression view screening shares one permuted
  bin matrix per resolution and caps moment scratch at 128 candidates.
  Binary histogram candidate rounds share residual/curvature vectors
  and train/validation coordinates, including the zero-initialized
  first offset step. These latter cache reuses also apply without C++.

All native kernels are optional and preserve the reference arithmetic
up to floating-point rounding. Compilation uses C++17, -O3 and
-ffp-contract=off, not fast-math. The current native backend is not
an end-to-end C++ trainer. Search control, coefficient solving,
neighbor queries and final portable evaluation remain in Python
with NumPy/SciPy/BLAS. Native buffers are not serialized, and the
portable v1 model format is unchanged.


## Reused design and curvature (Stage207, opt-in)

The exact-search reuse arm uses the fused primitive compiler for
regression as well as classification. The accepted inner training and
validation designs already contain all selected basis columns. Scatter
them into original row order, retaining only the final region IDs that
survive the Schur coefficient bound check; no second recipe evaluation
is needed. The full-row quadratic refit and candidate bank remain the
same. Each winning hat direction also reuses its computed projection.

For scalar smooth losses, the optional native weighted Gram kernel
accumulates the lower triangle in cache tiles, directly from A and w,
without storing the scaled n-by-p design. The native PCG loop performs
the exact full-row Hessian action, diagonal penalty, triangular
preconditioner solves and vector updates inside C++. A successful
recursive residual is independently rechecked with the reference
full-row operator before accepting the step. Failed solves retain the
original direct fallback. No fast-math or sampled objective is used.

The binary histogram regularization path already builds the anchor
Hessian and its shifted factors. Retain the selected factor and scale
it by the square root of the full/inner row-count ratio. It is an SPD
preconditioner, not a claim that the full-data Hessian equals the
scaled inner Hessian. The optional additive arm adds the actual
validation-row curvature at the selected logits. Full-row objective,
gradient, Hessian action, descent and stopping checks are preserved.

For the separate approximate view-selection arm, permute inner
validation rows with a deterministic seed and rank all metric views on
min(384,max(128,floor(4 sqrt(n_validation)))) rows. Promote the four
highest-ranked views plus the leading view from each disjoint pilot
half. If the best pilot gain is nonpositive, also retain the top six.
Each promoted view's pilot predictions are reused; query the remaining
rows, restore original row order, and apply the existing full
validation gain and mixture selection. All donor rows are retained.
No outer-test label informs the selection. This is a heuristic
screen, not a certified equivalent search or a coverage guarantee.
It is off by default and must be enabled independently.


## Shared metric families and local Gram (Stage208)

At a fixed query, the donor prefix of length k has its own radial
bandwidth h_k. Form donor-wise coordinate products once in coordinates
scaled by the largest bandwidth. Compute the first, response and
second moments for each k by separate normalized weight dot products
over the corresponding prefix. Rescale the centered moments by
h_max/h_k (or its square), retain ridge .05, and solve each small
system. This preserves the local weighted-ridge objective, apart from
floating-point arithmetic. The native SIMD-friendly layout streams
one coordinate-pair product at a time.

The separate experimental shared-tree bank partitions donors once in
the original coordinates. Raw and diagonal variogram metrics share
coordinate differences; the learned raw metric also uses a latent
bounding box. Each metric keeps its own top-k heap and distance bound.
For epsilon > 0 the search retains the per-metric approximate-distance
criterion, not the previous implementation's exact neighbor set.
Ties use donor index. The fused mode streams one query's neighbors
directly to the local Gram kernel, avoiding full validation-by-k
distance/index arrays for the supported families. Other geometries
and dimensions use existing paths. Stage207's approximate shortlist
takes precedence if enabled. No portable format change.


## Migrated-head preconditioning and guarded tensor growth (Stage209)

For differentiable Huber, softmax and independent logistic reference
heads, form L L^T = c A^T W A + Lambda (c = 1, .125, .25 respectively;
W is the observation weight diagonal or identity). Set theta=L^T beta,
D=A L^-T, and M=L^-1 Lambda L^-T. Optimize the exact objective
Loss(y,D theta) + .5 trace(theta^T M theta) with L-BFGS. This is an
invertible feature-space reparameterization, not a modified penalty,
subsampled likelihood, or diagonal approximation to softmax. One
factor is shared across every output. Reconstruct beta and verify the
original objective and gradient (infinity norm <=1e-4); fallback to
the original optimizer when not met. Store beta in canonical contiguous
layout for portable evaluation. Finite-precision solutions can differ.

The separate guarded enrichment arm first compiles the original
SharedBasis on a deterministic 80% inner partition, fits the actual
loss, and proposes up to 32 extra scalar basis functions on a bounded
768-row pilot. Residual gradient bin moments identify pair interactions.
A regularized 5x5 tensor lattice solve shares all output residuals;
up to two singular directions per selected pair and coordinate system
become existing tensor recipes. Include remaining hinge/quadratic
recipes. Rank by conditional Schur gains of a common-curvature
quadratic surrogate and update the cross moments after each selected
direction. Huber uses a positive curvature floor for screening;
multi-output residuals are normalized per output only for discovery.
The full actual objective is used when fitting and evaluating heads.

Accept the expanded dictionary only when heldout mean loss improvement
exceeds half its paired standard error plus .001 times original
mean loss. Retain the inner-trained representation and refit all
coefficients on all outer training rows; if rejected, fit the original
full-training reference basis. There is no outer-test information
in selection and no universal prediction guarantee. Initial scope:
unweighted Huber and multi-output squared, moderate dimensions. The
primitive recipes and portable evaluator are unchanged.


## Shared multiclass contrasts and conditional local spans (Stage210)

For a positive diagonal coefficient penalty, the minimizer of the
joint softmax objective has zero class-common component. An orthonormal
Helmert basis spans the remaining K-1 class contrasts. Newton-PCG
applies the exact row class curvature J_i = diag(p_i)-p_i p_i^T to
a matrix of logit perturbations. No dense (pK)-square Hessian is
constructed. A shared feature Gram uses trace(J_i)/(K-1), with
observation weights and a positive numerical floor. Diagonalize
the average class covariance in the contrast space and factor one
scaled shared Gram plus the original penalty per class direction.
These separable factors are preconditioners only. All Hessian actions
use the actual all-row curvature. Bounded inexact PCG, descent and
Armijo checks precede an independent original-coordinate gradient
certificate (infinity norm <= 1e-4). If not met, warm-start the
established contrast L-BFGS, which has its own reference fallback.

The separate adaptive representation uses a stratified inner holdout.
A validation temperature diagnostic proposes a single ridge change
(.1 or 2 instead of .5). A deterministic training-only pilot of at
most 1024 rows generates two metric families: bounded rank/raw axes
and up to eight supervised ridge/SVD directions. Residual energy
weighted farthest-point sampling places up to 48 centers per family.
Two bandwidth multipliers, with bandwidths grouped by three support
quantiles, yield at most 192 standardized Gaussian candidates.
For each of the two local spans (compressed Schur-SVD directions,
at most min(8,K-1); individual conditional-Schur-selected columns,
at most 48), share the common-curvature feature factor and cross
statistics. Let P be the profiled feature correction for a candidate
span Z. Optimize the actual joint penalized loss in the affine
subspace beta_new=beta-P gamma, f_new=f+(Z-A P) gamma. The original
ridge contributes its exact linear and quadratic terms in gamma.
The curvature used to choose P is a surrogate, not an exact full
class-coupled profile. Compare heldout losses with the same Stage209
paired heuristic guard. Only the selected expanded representation
receives the all-training-row joint refit. Inner-head training is
bounded to 3072 rows for sufficiently large tables of at most 24
adapted features. This may change the accepted representation.
Validation controls selection but is not an out-of-sample guarantee.

The local spans are expressed as existing global vspan instructions
in the reference engine's design extras. Training and Python inference
reuse metric coordinate matrices across kernel groups. Export drops
exact zero coefficients and their unused centers per atom (one center
per atom in the individual-column arm), retaining the existing
format v1 and older-reader compatibility. Different floating-point
summation orders can cause tiny numerical differences. No training
optimizer is required for portable inference.


## Shared quadratic profiles and residual resolution (Stage211)

For unweighted squared multi-output regression, retain one shared
feature-space factor L with L L^T=A^T A+Lambda and coefficient
matrix beta. Batch the primitive dictionary screen on at most
1024 pilot rows in blocks of 128 candidates. Reuse coordinates
and grouped pair indices across outputs. The first tensor enrichment
uses the Stage209 normalized-residual pilot (<=768 rows), top eight
pair interactions, 5x5 rank/raw lattice solves and at most two
shared singular directions per lattice. Greedy Schur selection
uses a dense residualized candidate block for <=256 candidates and
lazy Schur rows otherwise. Summation order and ties may differ.

For ordered candidates Z and validation columns W, compute the
inner cross moment C=A^T Z, new Gram Z^T Z and new response moment
Z^T Y once. With P=(A^T A+Lambda)^-1 C and
S=Z^T Z+.5 I-C^T P, the joint ridge solution is
gamma=S^-1 (Z^T Y-C^T beta), beta_new=beta-P gamma.
Every prefix uses the leading principal block of the same Schur
Cholesky factor. Validation predictions use B beta+(W-B P) gamma.
No approximate loss or per-output independent refit is involved.
After acceptance, combine the saved inner blocks with only the
validation contribution and solve once for the full-training
coefficients. The original target scales, .5 coefficient ridge
and 1e-6 intercept penalty are retained.

Adaptive mode uses the first accepted joint fit as a new residual
source. Propose shared 17-knot univariate spline directions and
9x9 tensors on the top four residual pair interactions, each in
rank/raw coordinates. Compare prefixes of 4,8,16,32 additional
directions using a single block factor. Accept only when the
mean validation improvement over the first accepted fit exceeds
the Stage209 paired heuristic guard (half a standard error plus
.001 of mean reference loss). If the first span is rejected,
skip finer resolution; this may miss signals requiring an initially
finer basis. No outer-test labels inform the search. The row-wise
inner holdout is downstream of the fitted outer input adapter and
does not support grouped or temporal validation, nor guarantee
accuracy under shift. All fitted functions use existing root
recipes; no new portable instructions. Check the final original
ridge normal-equation residual using accumulated statistics;
fallback to the reference route if the numerical check fails.


## Sparse moments and logarithmic structure pilots (Stage212)

A piecewise-linear spline has two active knots per row; a tensor
product of two such splines has four active knots. Accumulate only
the corresponding 2x2 or 4x4 Gram contributions and response
cross-products in the optional fused C++ kernel. The dense reference
fallback uses the same spline basis and objective. Since the
unclipped spline basis B partitions unity, B^T 1 = (B^T B) 1.
The mean of B c is therefore available from its Gram alone, and
the centered variance is (c-mu 1)^T (B^T B) (c-mu 1)/n.
No dense lattice or prediction array is needed for these statistics.
The grouped-pair kernel shares bin indices across all outputs.
The initial primitive dictionary Gram is extended by cross/new
blocks instead of recomputing it after screening; the accepted
Schur factor is reused as the leading block in the next refinement.
These are objective-preserving arithmetic changes, subject to
floating-point differences in selection ties.

The separate log mode uses a deterministic Floyd uniform sample
without replacement of m = ceil(32 log2(n)^2) rows (bounded by n,
minimum 1024 where feasible). When m >= .35 n, use the exact
full-row search instead. The sampled search and its inner holdout
are restricted to the sampled rows; a rejected enrichment compiles
the reference dictionary on that sample, not the full dataset.
Both accepted and rejected sampled dictionaries receive an exact
all-row quadratic ridge fit using 4096-row design blocks and a
normal-equation residual certificate. Model accuracy can change.

For fixed adapted dimension d, outputs K and candidate/active
basis caps, the dominant sample-dependent algebra of structure
selection is O(m); quantiles/sorting and Floyd index sorting may
cost O(m log m), i.e. O(log^2(n) log log(n)) in the sampled
regime. This is a conditional structure-search bound, not an
end-to-end polylogarithmic learning bound: input adaptation and
the exact full-data fit read all rows. The final Gram/response
accumulation costs O(n(p^2+pK)) for p active columns (plus basis
evaluation), with O(p^2+pK+4096p) design/statistics workspace
excluding the input, adapted data and coordinate/target blocks.
The nonuniform-weight reference path, fallback after a failed
numerical certificate, and supervised wide-feature preprocessing
do not have the same sampled structure-search guarantee.
Grouped or temporal validation is still not supported. There is
no claimed uniform generalization guarantee from m=O(log^2 n).


## Shared residual shapes and finite-pool informative discovery (Stage213)

The Stage212 outer sample and uniform inner train/validation partition
remain unchanged. Candidate discovery no longer has to estimate
spline shapes from just the 768-row conditional screening sketch.
Generate shared tensor/univariate directions using the whole inner
fitting pool. Their Gram and residual cross moment are rescaled by
min(768,N)/N to preserve the original discovery-scale regularization.
Reuse the Stage212 sparse-support kernel and normalization identity.
For d<=24 and K<=32, rank interaction pairs on all inner fitting
rows; otherwise form the top-24 pair shortlist on a bounded uniform
768-row sketch, then re-score only those pairs on the fitting pool.
Regenerate the sketch after an accepted first span.

The optional informative arm forms a bounded-dimensional moment
signature from six randomized whitened active-basis directions,
at most four projected residual directions, their cross-products,
squared components and up to four residual-correlated rank axes.
The estimated leverage and residual energy help define strata;
clipping and standardization affect only this proxy, not the actual
moments. Candidate partitions include the top four residual pair
grids (5x5), eight energy/leverage bins, and the strongest marginal
rank axis crossed with energy/leverage bins. These use only the
inner fitting pool. For a finite pool of N rows and proxy vectors
s_i, let N_h be cell size, S_h^2 the trace of its sample covariance
(with divisor N_h-1, zero for singleton cells), and m_h its allocated
sample count. Conditional on the pool and partition, the trace of
the covariance of the stratified mean is

V = sum_h (N_h/N)^2 (1-m_h/N_h) S_h^2/m_h.

Use a .4 proportional / .6 Neyman allocation (Neyman mass
N_h sqrt(S_h^2)), integer-rounded with 1<=m_h<=N_h and fixed sum.
Select the smallest tested budget (2/3, 3/4, 5/6, 11/12, or 1
times the original min(768,N) budget, rounded up) whose best
partition has V <= the uniform baseline variance; at equal budget
require an 8% variance reduction. If the reference proxy variance
is negligible or no candidate qualifies, use uniform sampling.
After partition and allocation selection, draw uniformly without
replacement inside each cell. Each selected row has weight
m0*N_h/(N*m_h) where m0 is the original discovery budget.
Conditional on the finite scored pool, the weighted sum estimates
m0/N times the pool sum without bias. The weights enter only the
candidate Gram, cross-gradient and conditional Schur screen, via
sqrt-weighted design/residual rows and the corresponding weighted
base gradient. A nonlinear greedy selection need not itself be
unbiased. Proxy variance does not bound actual candidate-score
variance, generalization, or prediction loss.

The inner fit and validation losses are unweighted, and the final
streamed ridge refit uses all outer training rows. The prior input
adapter caveat and group/time shift limitation remain. No extra
outer-pilot rows are used; for fixed d,K,p and candidate caps,
bounded-dimensional signature and partition computations are
linear in the pilot size plus sorting, preserving the Stage212
conditional O(log^2(n) log log(n)) structure-search bound in the
sampled regime. The end-to-end fit still reads all training data.
This is not an adaptive population-wide scan.


## Fused support moments and direct Schur discovery (Stage214)

On the Stage212 logarithmic pilot's inner fitting pool of N rows,
draw a common signed hash map S with at most 768 buckets. If N<=768,
use the identity instead. For each lattice or univariate spline
basis B, the optional C++ kernel visits just the four or two active
knots of each row and accumulates G=B^T B, H=B^T R and T=S B
together. Shape learning uses the same regularized moment system
as Stage213, with the original discovery-scale mass m0=min(768,N).
For centered and normalized knot coefficients c, contraction gives
exact norm squared c^T G c, response cross moment c^T H and
sketch T c (undoing shape-moment mass scaling where necessary).
Retain these contracted statistics rather than the n-by-candidate
evaluation matrix. Cache entries are tied to their recipe objects.
When a normalized knot value is outside [-8,8], clipping may
destroy linearity; the direct moment kernel evaluates the original
clipped function rather than reusing unclipped statistics. Primitive
candidates are also reduced directly in the native kernel. Compiler-free
fallback uses bounded candidate-column blocks and sparse-support
row blocks, rather than the entire candidate design.

Use the same S for the active design and candidate bank, optionally
identity on small pools. Rescale nondegenerate sketch columns to
their exact full-pool norms, then scale all covariance moments
by m0/N. The joint approximate curvature is positive semidefinite
because it is formed from one joint sketch. Positive original ridge
penalties yield a positive definite regularized system; use exact
full-pool scaled residual cross moments and active penalty gradient
as its linear term. Greedy Schur updates operate on a dense
candidate Gram for q<=256 or on lazy sketch-space cross rows for
larger banks. Diagonal rescaling is not an unbiased covariance
estimator; collisions, close score ties and approximation error can
change the selected dictionary. A nonzero original column whose
sketch cancels is not divided by zero (counted in diagnostics).
Identity sketch matches the full-pool conditional surrogate up
to numerical summation. No uniform bound on prediction error or
selected basis identity is claimed.

Only selected functions are expanded for the exact inner profile,
unchanged validation guard and final original-scale ridge solve.
The separate compiled arm keeps Stage213 shared uniform conditional
selection, so it isolates the mixed-dictionary evaluation change.
A private native renderer encodes constant/raw/rank, hinge, quadratic,
tensor and single-axis uniformly knotted projection recipes. It
renders selected functions into one matrix, and reuses one encoding
over 4096-row final fitting blocks. Unsupported recipes fall back
to the original evaluator. The arithmetic is equivalent up to
floating-point interpolation and accumulation order. Portable v1
retains the original recipe representation and inference evaluator.

For fixed adapted dimension, output count, dictionary caps and
sketch width, the dominant new candidate-statistics scan is linear
in the inner logarithmic pilot size, and does not add a population
scan. Outer/primitive and wide pair-shortlist sampling remain.
For q candidates and p active columns, the additional sketch
workspace is O(768(p+q)+q K) plus one local lattice block;
dense Schur workspace O(q^2) is capped at q<=256, otherwise
O(q(p+limit)) for cross factors and lazy rows. Existing inner
design/coordinate arrays are not included in this workspace bound.
The full-data coefficient fit still requires a linear scan of all
training rows. The conditional structure-search polylogarithmic
bound and input-adapter/shift caveats of Stage212 remain.


## Exact accepted-dictionary moment ledger (Stage215)

Freeze the Stage214 dictionary on the same outer pilot and the same
inner fitting and validation partition. On accepted first or second
blocks, the exact inner Gram and response blocks are already present
in ProfileMoments. Append the validation-only moments for the selected
prefix. Return an ephemeral ledger of the full-pilot Gram G_P and
response H_P in that dictionary's column order, instead of discarding
those statistics after selecting the structure. If enrichment is
rejected, the original reference dictionary is compiled on the
whole pilot and its exact moments are retained instead.

A fixed dictionary evaluated at any row uses the same fitted
coordinate mapping. For the sorted unique pilot indices P and the
disjoint complement Q, G=G_P+G_Q and H=H_P+H_Q. These are unregularized
moments. Apply the original ridge penalty exactly once, after merging
the partitions. Validate the pilot row count and sorted distinct
indices, dictionary/target dimensions, and total processed row count.
Complement iteration masks only one 4096-row block at a time. No
population-size mask or population-by-basis design is stored. For
p accepted columns and K outputs, the additional ledger storage is
O(p^2+pK); the final accumulation changes from n rows to n-m rows.
The input adapter still reads all rows; the end-to-end asymptotic
bound is not sublinear. The structure-search budget is unchanged.

For the direct moment arm, use exact unsketched normalized residual
moments Z^T R from the candidate screen, restore target scale, and
recover Z^T Y=Z^T(Y-A beta)+(A^T Z)^T beta. The exact accepted
Gram supplies active norms and active residual cross-moments
H-G beta in subsequent screens. For the initial primitive basis,
the intercept Gram column gives A^T 1, so normalized target moments
can be recovered from A^T Y and the location/scale. Use direct
centered products for output columns with absolute mean greater
than 1e4 times the normalization scale; disable residual response
reconstruction for the profile if any such output is present.
These are finite-precision safeguards, not error bounds. Cache the
inner fitting and validation target arrays instead of gathering them
for every operation. The sketched Schur Gram is still approximate;
it is not treated as an exact cross-Gram. Selected-column cross and
new-new Gram blocks must still be calculated exactly, using the
original evaluator, and the validation guard remains unchanged.
All algebraic equalities are in real arithmetic. Numerical certificate
checks the accumulated normal equations; independent tests recompute
the dense objective and moments against original target data.


## Shared hierarchical support-overlap final fit (Stage216)

An accepted tensor/projection direction is often globally supported
even though only four/two primitive knot functions are active at a
row. Do not infer that its accepted-column Gram is sparse. Instead,
group compatible functions by their exact coordinate and axis/pair.
Take the union of coarse/fine breakpoints and prolong each original
piecewise-linear or bilinear function to that grid, including
centering and normalization. Raw/rank/hinge and cross-axis quadratic
columns can be included in compatible groups. Clipped splines whose
normalized knot values can exceed [-8,8], multiaxis projections,
self-quadratics, singletons, and unsupported cases use original
dense singleton evaluations. No false cross-group orthogonality
assumption is made.

Write the frozen accepted dictionary as A=B C, with sparse local
interpolation design B and a fixed block coefficient map C.
Each linear group uses two row-local atoms, each bilinear group
four, and each singleton one. On the disjoint complement Q,
accumulate M=B_Q^T B_Q and U=B_Q^T Y_Q in bounded 4096-row CSR
blocks, retaining sparse overlap moments rather than rows. Atom
Gram blocks within a single local grid have zeros where supports
do not intersect. Across different groups, blocks can be dense.
The exact coefficient Hessian action is

(G_P + Lambda) v + C^T M C v,

where G_P is the existing Stage215 unregularized pilot Gram.
The right-hand side is H_P+C^T U. The original penalty is applied
once. No full p-by-p complement Gram is necessary and no data
rows are revisited by iterative optimization.

For a group with q columns and a<q atoms, take the thin right
singular vectors of the group's coefficient matrix as an orthonormal
map T_g of width a, retaining all a directions (no tolerance-based
rank truncation). The omitted null directions do not affect A and
only increase the original equal ridge penalty. Intercept remains
a separate singleton. Assemble block-orthogonal T; solve in the
exact retained span with T^T Lambda T and map back beta=T z.
For auto, use a reduced dense solve when r<=.75 p; otherwise
pilot-whitened CG (simultaneous independent right-hand sides,
40-iteration cap). Use a fresh transformed residual and the
original-coordinate normal-equation residual as numerical
certificates; failure falls back to the Stage215 streamed solve.
The certificate checks exact factorized moments up to finite
precision; independent tests also recompute the original dense
objective. The existing pilot Gram remains dense, and reduced
preconditioners/solves may be dense. This is not an end-to-end
Gram-free training algorithm.

For n_Q complement rows, s possible active atoms per row,
a atoms and K outputs, the overlap accumulation requires
O(n_Q (s^2+s K)) sparse arithmetic plus coordinate evaluation,
with implementation-dependent sparse multiplication costs.
It retains O(nnz(M)+nnz(C)+nnz(T)+a K+bs) atom-statistics and block
workspace (b=4096), plus the existing pilot and small coefficient
systems. In contrast, the dense complement path costs
O(n_Q(p^2+p K)). Cross-group density, sparse overhead and the
current small group widths can defeat this reduction. A conservative
structural gate rejects those cases before scanning complement rows.

The optional nested renderer exploits raw-knot nodes being a subset
of the fine CDF nodes. One fine interval search determines both
interpolants; keep coordinates in row-local C++ arrays and evaluate
all selected recipes before advancing the row. It avoids constructing
four coordinate matrices in the final complement pass. Preserve
the original clipping and endpoint rules, and fall back for unsupported
recipes, nonnested grids, unsafe slopes or unavailable compiler.
This separate exact-arithmetic acceleration also helps ordinary
dictionaries, where overlap is usually not beneficial. It does not
change the outer logarithmic pilot or portable evaluator.


## Adaptive shared spatial spline blocks (Stage217)

Retain the Stage216 accepted parent dictionary and exact inner
normal equations. The new expansion unit is a group of canonical
nodal functions on one coordinate family and resolution, not a
separately fitted residual direction. The parent includes the
existing primitive functions and learned tensor/projection
directions. This is a residual-driven enriched shared space, not
a wholesale replacement of the original structure search.

For axis families, candidate resolutions are 9 and 17 nodes;
for pair families, 5 and 9, or 9 and 17 when a learned or
accepted parent already has at least 9 nodes. Include both rank
and raw coordinates. Screen all adapted axes and at most the
top six residual pairs (two coordinate modes each) plus eight
existing pair families. Scan the inner fit pool, not the full
population. A native kernel obtains the exact diagonal norm
and residual cross-moment of each coarse/fine node in one pass,
sharing the finest coordinate lookup. The fallback evaluates
each level with sparse support and bincount. For each canonical
hat phi_j set s_j=max(sqrt(sum(phi_j^2)/N), .125) and use phi_j/s_j,
without centering: this preserves exact local support and is
inside the existing clipping bounds. Remove nodes with norm
squared below .5 and any already accepted node of the same
family and resolution. Partition one-dimensional grids into
blocks of at most four adjacent nodes, and pair grids into
blocks of at most 3x3 adjacent nodes. Parent/child spaces are
additive and compatible by knot prolongation, but do not form
a strict adaptive-mesh tree.

The cheap patch score sums diagonal residual-improvement proxies
and divides by block width^(.35). Keep at most 24 patches with
at most four per family/resolution. Reuse exact response and
diagonal moments for shortlisted nodes; compute signed sketches
only for those nodes, not the entire candidate grid. A common
768-bucket map (identity for smaller pools), column norm matching
and scaling to discovery mass min(N,768) give a joint PSD
approximate curvature. Include the actual scaled active gradient
s A^T R - Lambda beta/target_scale in the Schur residual,
where R is the standardized residual and s=min(N,768)/N.
A direct residual product avoids large-location cancellation.
After selecting a complete block with largest conditional gain
per width^(.35), update the remaining surrogate Schur matrix
and gradient by eliminating that block. This handles overlap
between families, resolutions and blocks, rather than ranking
each patch independently. At most six groups and 48 nodes are
proposed per round. Use exact ProfileMoments to evaluate complete
prefixes on the same inner validation set; accept only a prefix
passing the existing improvement guard. Reuse the exact accepted
moments and update residuals for the next round. Multi allows
two rounds and 64 new nodes; compact one round and 32. The
same validation set is reused, so this guard is not a formal
generalization guarantee. The sketch is not used as exact final
curvature. Additional capacity can improve or worsen test loss.

For the final disjoint complement Q, let A be the global parent
design and Z the accepted canonical local-node design. Z has
at most 2/4 nonzero nodal functions per family/resolution at a
row, often fewer when only patches are selected. Carry forward
the exact Stage215 pilot moments; accumulate the base Gram and
response with BLAS and accumulate Z^T A, Z^T Z and Z^T Y using
only actually active local nodes. A native row-local kernel
shares the nested raw/rank coordinate search with the base
renderer and updates local moments without storing Z. The
fallback builds bounded CSR local matrices. Solve the original
regularized block system by eliminating the dense parent Gram
and solving the local Schur complement; the original coefficient
order, penalty and portable recipe representation are unchanged.
The final residual certificate is evaluated in the original
block coordinates; numerical failure falls back to Stage216.
This avoids dense per-row local evaluation and local Gram
multiplication, not all dense matrices: parent and final
coefficient-space Schur matrices remain dense, as does the
existing pilot ledger.

With p parent columns, q added local nodes, average a actual
local nonzeros per row and K outputs, the complement accumulation
arithmetic changes from O(n_Q((p+q)^2+(p+q)K)) to
O(n_Q(p^2+pK+ap+a^2+aK)) plus coordinate/support lookup and
block solves. Workspace is bounded by the original 4096-row
parent design and small coefficient moments; the native path
does not materialize the local design. The structure work
depends on the same logarithmic-size pilot and bounded family,
resolution, shortlist and round caps. The full-data fit still
requires a linear pass. No claim that total work is polylogarithmic
or that the additional capacity is free.


## Unified residual function/space/resolution competition (Stage218)

Keep the initial ProfileBasis primitive dictionary. Unlike
Stage217, do not finish a direction-only expansion before
considering local nodal blocks. Each round competes between
primitive hinge/quadratic corrections, learned shared residual
spline directions on a coordinate family, and groups of
canonical nodal functions on the same coarse/fine grids.
The chosen family resolution becomes the parent for future
candidate resolutions. A pair family with an accepted
resolution >=9 can propose the 9/17 pair in a later round;
otherwise use 5/9. Axes use 9/17. This is nested-grid
enrichment, not a conforming adaptive mesh.

For a fine-grid support design B_f and a coarse design B_c,
the prolongation P is the sparse evaluation of coarse hats
at fine nodes (Kronecker product for tensors). Exactly in
real arithmetic B_c=B_f P. With fine Gram G, actual residual
product H, and signed bucket sketch S, obtain coarse moments
as P^T G P, P^T H, S P. Compute geometry from the finest grid
once for each coordinate family/resolution; a bounded per-fit
LRU retains G, its coarse restriction, and lazily computed
fine sketches. Across residual rounds, reuse the same signed
bucket map and geometry; compute fresh residual response
products, never reuse old residual products. Cache keys are
private to the fixed inner training coordinate set. Fine Gram
and residual products for broad family screening use the
Stage212 sparse moment kernel or bounded 512-row fallback.
Detailed sketches are computed only after screening. The
48 MiB cap covers retained cache arrays, not the shortlist,
transient moment blocks, coordinate copies or process RSS.

Screen the axes (rank/raw) and the top six residual pairs
(both coordinate modes) plus up to four existing pair
families. Use a combination of aggregate diagonal node
improvement and maximum individual node proxy to select
four/six axis and four/six pair families for detailed search
(lean/balanced). Learn up to two smooth ridge/SVD directions
per shortlisted family and level, preserving the shared
support representation. If unit-variance normalization would
clip a direction, increase its scale enough to stay in the
existing [-8,8] range. This is a new representation and
regularization choice, not an assertion of equivalence to
the old clipped learned function. It permits exact
contraction of support moments for all retained directions.
Canonical patches retain the Stage217 normalization floor
and omit near-empty or previously accepted identical nodes.
Primitive candidates include unused hinges, self quadratics
and up to 32 screened cross quadratics. All candidate
response terms are exact on the inner fit pool. Retain up
to 48 singleton and 16 spatial-block groups after cheap
diagonal scoring, with at most four local proposals per
family and resolution. Bounds do not grow with population
row count.

Build one joint norm-matched signed sketch and PSD conditional
curvature for the mixed pool, scaled to min(N,768) discovery
mass; use actual standardized residual products and active
ridge gradient. Compare singleton and whole-block conditional
gain divided by sqrt(block width). Eliminate each selected
group in the common Schur surrogate, so it reduces the
remaining gains of overlapping directions, regions and
resolutions. Vectorize singleton and equal-width block scores.
This is a heuristic cost adjustment, not an optimal
complexity penalty or proof of generalization. Exact
ProfileMoments on inner rows evaluate a bounded set of complete
group prefixes (rounded up from 4,8,16,24,32 to whole blocks).
Reuse candidate residual cross-products to reconstruct
selected response moments when target location is safe;
otherwise calculate exact direct response products.
Carry accepted Gram/cross/response blocks to the next
round. The same heldout inner set is reused, and an
accepted prefix can worsen truly out-of-sample loss.
Round caps are 24 columns, at most two/three rounds, 48/72
new columns in lean/balanced. Model width may be smaller
than the cap because the exact validation guard can reject
or truncate an expansion.

At the end, permute canonical local nodes to a suffix and
apply the identical permutation to pilot Gram and response.
The Stage217 exact sparse-local complement solver applies
when >=8 local nodes remain; otherwise or on failure, use
Stage216's established exact solver. No change to original
ridge penalties, public API or portable format. Original
full-row fits solve exact accepted pilot moments. The
geometry cache and prolongation reduce repeated computation
in structure discovery, while the final sparse-local
accumulator avoids dense local feature work on complement
rows. The outer polylogarithmic pilot is unchanged; all-row
final fitting still requires at least a linear scan.

## Stage227 experimental multiclass probability mixture

An inner stratified pilot fits the global basis, and a guarded RBF span
candidate competes with the root. Three-way cross-fitted structure selection
provides calibration probabilities on the inner validation set. Final
structure selection uses the entire inner validation set, and a native
mixed-precision Newton-PCG head refits on all rows with an independent
original-gradient check and reference fallback. This is not full OOF
retraining; calibration can shift after the final refit.

The local mixture uses two coordinate views, raw and supervised metrics,
weighted 4/8/32-neighbor distributions and class-nearest distances.
All donor coordinates come from inner training rows, with a logarithmic
pilot-derived cap and an absolute 32768-row bound. Expert temperatures
and a nonnegative partition-of-unity convex probability gate use the
cross-selected calibration rows. Gate mass is capped at .8, retaining
at least .2 of the parent probability. Multiclass decision scores are
log probabilities for the mixture, so softmax recovers its probabilities.
The data-only portable evaluator validates donor geometry, labels,
temperatures and gate constraints, then uses a NumPy implementation
with stable index ties; it requires no native compiler. Old portable
files remain supported; older readers reject the new field.
