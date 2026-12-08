# Structured architecture and algorithms

The primary engine separates input adaptation, function representation,
loss definitions and coefficient optimization. Legacy finite-state and
fused estimators are no longer the default.

## Input representation

The adapter passes finite numeric input through unchanged. It learns
training medians for missing numeric entries and an indicator when
missingness was observed. A categorical column has at most 16
frequency-ranked levels plus other and missing states. No target encoding
or inference-time fitting is used. The resulting design is limited to
64 input features; missing/category expansion is counted in that limit.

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
