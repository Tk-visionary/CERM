# Model equations and learning algorithms

CERM is a family of tabular learners, not one common loss or one globally
optimal search algorithm. The equations below describe the implemented
statistical components in the source checkout. Discrete search, numerical
solvers, weighting and deployment have separate boundaries; see
[mathematical guarantees](guarantees.md) and [task support](tasks.md).

## Common notation and finite-state representation

Let x_i be an adapted input, y_i its response and a_i a nonnegative sample
weight (one when omitted). Write q_j,l(x) for the fitted state of feature j
at resolution l. Numeric features use nested quantile states (typically
4/8/16) or a supported classifier-specific Newton encoder; categorical
features use identity states or fitted quotient states. Missing-value
adaptation is schema- and estimator-dependent. A state table maps a finite
tuple of state indices to a coefficient.

A representative fitted predictor has the additive form

```text
f(x) = b + sum_j U_j(q_j(x))
         + sum_(j,k) P_jk(q_j(x), q_k(x))
         + sum_h B_h(x).
```

Actual designs use nested reference/residual coordinates rather than
independent full tables for every level. Conditional blocks B_h occur in
the classifier, not in every regression family. Table lowering stores the
fitted contribution of each represented coordinate, not a new learner.
Candidate ranking uses the relevant training representation; preprocessing
and selection partitions are estimator-specific. Do not assume that every
public task uses the fused regressor's fold-local adapter contract.

## CERMClassifier: binary classification

The binary head maps a logit z(x) to sigmoid(z(x)). For fixed finite-state
design Z and coefficients theta, its regularized logistic objective has
the form

```text
z_i = b + Z_i theta
minimize sum_i a_i [log(1+exp(z_i)) - y_i z_i]
         + (1/(2C)) ||theta||_2^2.
```

This is the usual L2 logistic convention; exact intercept treatment and
solver scaling follow the fitted LIBLINEAR/hybrid solver. For the ordinary
MI ranking, unary features are ranked by empirical I(q_j;Y), and pair
ranking uses I((q_j,q_k);Y) - max(I(q_j;Y), I(q_k;Y)). Other ranking modes
use Newton gains. For a cell S, with current positive probabilities p_i,

```text
G_S = sum_(i in S) a_i (y_i - p_i)
H_S = sum_(i in S) a_i max(p_i(1-p_i), 1e-8)
gain = (1/2) sum_S G_S^2 / (H_S + lambda).
```

This is a regularized quadratic-model improvement, not an exact reduction
of the full nonlinear logistic loss. Directed conditional blocks use a
coarse gate and fine target states. Conceptually a conditional column is
1{gate} (1{target state} - pi) times a shrinkage scale, with pi derived from
the fitted curvature mass. The base and conditional/hybrid candidates are
scored on held-out data; complexity costs and selection strategies can
change the chosen structure.

Training outline: adapt input; fit/rank nested state codes; fit candidate
logistic designs; rank conditional blocks and evaluate hybrid candidates;
select under the configured risk/complexity rule; refit the chosen
structure; optionally calibrate; construct semantic and optimized programs.
The classifier's optional search cache is a proxy, not certified pruning.

Implementation entry points: `src/cerm/estimator.py`,
`src/cerm/_internal/cerm_hierarchical_residual_legacy.py` and
`src/cerm/_internal/cerm_quotient_block.py`.

## Multiclass and multilabel classification

For K classes, the default independent OVR classifier fits K binary
heads, obtaining logits z_k. Multiclass probability coupling uses

```text
p_k(x) = exp(z_k(x)) / sum_l exp(z_l(x)).
```

This is not the same statistical training objective as joint multinomial
maximum likelihood. The experimental shared path selects one target-neutral
finite-state design and fits either separate OVR logits or a joint softmax
head. Its auto objective compares those endpoints and same-design blends
with a validation penalty and fallback to OVR. Adaptive class-specific
state deltas add bounded class-masked lookup terms.

For multilabel targets Y_ik in {0,1}, independent heads return one
sigmoid probability per label. Prediction thresholds are fixed or fitted
on held-out data. Shared mode uses one selected design and separate heads.
These are marginal labels, not a learned joint dependence distribution.
See the weighting/adapter restrictions in [task support](tasks.md).

Implementation: `src/cerm/estimator.py`, `src/cerm/multioutput.py`,
`src/cerm/shared_multitask.py`.

## CERMRidgeRegressor: historical finite-state mean

For a state S, its between-group score measures the fraction of total
response variation explained by group means:

```text
B(S) = sum_s A_s (mean_s(y) - mean(y))^2 / total_squared_deviation
A_s = sum_(i: S_i=s) a_i.
```

The implementation guards the denominator for degenerate targets. Pair
ranking evaluates incremental between-group explanation. After feature and
candidate ranking, a selected standardized numeric linear design L and a
finite-state design Z define a two-stage fit, not joint Ridge over all
columns:

```text
(b_L, beta) = argmin sum_i a_i (y_i - b_L - L_i beta)^2 + ||beta||^2
r_i = y_i - (b_L + L_i beta)
(b_Z, theta) = argmin sum_i a_i (r_i - b_Z - Z_i theta)^2
                       + alpha ||theta||^2
f(x) = b_L + L(x) beta + b_Z + Z(x) theta.
```

When the linear or state component is omitted, the corresponding
implementation branch uses its baseline/intercept fallback. Candidate
validation uses MSE, and the one-standard-error rule chooses a small
design within the best observed MSE plus its estimated standard error.
That is a parsimony rule, not a confidence guarantee or a proof of the
global optimal architecture. The selected configuration is refitted and
lowered to Ridge semantic/portable/native programs.

Implementation: `src/cerm/regression.py`.

## CERMRegressor / CERMFusedRegressor: fused residual V2

Fit a finite-state mean baseline m(x), and compute training residuals
r_i = y_i - m(x_i). Distinct internal residual quantiles t_j define
binary threshold labels Y_ij = 1{r_i > t_j}. There are at most
n_bins - 1 interior thresholds after removing duplicates and endpoints.

For a fixed selected design Z and fitted threshold-axis spline basis
B(t_j), the convex logistic head has a shared intercept b, threshold
coefficients v and state coefficient matrix W:

```text
eta_ij = b + (v + Z_i W) dot B(t_j)
p_ij = sigmoid(eta_ij)
L = sum_ij a_i [log(1+exp(eta_ij)) - Y_ij eta_ij] / (A*T)
    + (||v||^2 + ||W||_F^2)/(2*C*A*T)
A = sum_i a_i, T = number of thresholds.
```

The fitted threshold basis is fixed during the convex solve; there is no
joint knot optimization. L-BFGS-B solves this objective numerically, with
retry/fallback for unusable solutions. Finite output is not the same as
certified convergence. The optional monotone projection acts on survival
values before integration, not on the training likelihood.

For endpoints t_0 = min training residual, t_(T+1) = max training
residual and p_0=1, p_(T+1)=0, the correction is trapezoidal integration:

```text
h(x) = t_0 + sum_(j=0..T) (t_(j+1)-t_j)*(p_j(x)+p_(j+1)(x))/2
prediction = m(x) + gamma*h(x).
```

This approximates the bounded residual expectation identity
E[R] = lower + integral_lower^upper P(R>t) dt. It does not extrapolate
unobserved tails. For the large-sample branch, gamma is calibrated on
separate held-out rows using

```text
gamma = clip( sum_i a_i r_i h_i / sum_i a_i h_i^2, 0, 1 ).
```

A tiny denominator gives zero. A separate evaluation subset scores
candidates by RMSE and applies parsimony and a minimum relative improvement
gate. The small-sample branch uses cross-fitted baseline and raw correction
predictions, evaluates the deployed unit-scale correction, and promotes
only when the configured improvement and available-head conditions hold.
Otherwise the current mean is used. Target-dependent adapters are fitted
within each selection partition, and the final fit uses all training
data. Threshold collapse can select the mean-only branch.

Optional adaptive state resolution changes the representation. Efficient
and native backends use restricted certified pair screening, shared code
views and warm starts; the reference path remains the default. Neither
the gate nor certification of a ranking criterion proves external
prediction improvement.

Implementation: `src/cerm/fused_regression.py`,
`src/cerm/_internal/cerm_fused_regression.py`.

## CERMGeneralizedRegressor: loss-specific heads

This estimator uses the historical finite-state representation-selection
backbone (not the fused residual procedure), and refits a head for the
requested objective on its chosen state/linear design. Let eta be its
linear predictor, e = y - eta and mu = exp(eta) for log-link objectives.

| Loss | Data-loss form (up to constants and positive factors) | Domain / prediction |
|---|---|---|
| Huber | s * (1 + H_epsilon(e/s)), with H_epsilon(u) = u² inside the threshold and 2 epsilon abs(u) - epsilon² outside | Real targets; sklearn HuberRegressor jointly estimates positive scale s. |
| Quantile | max(tau e, (tau-1)e) | Real targets; pinball loss, optional several quantiles. |
| Poisson | mu - y log(mu) | Nonnegative targets, log link. |
| Gamma | y/mu + log(mu) | Strictly positive targets, log link. |
| Tweedie | mu^(2-p)/(2-p) - y mu^(1-p)/(1-p) | Nonnegative targets, 1 < p < 2, log link. |

Regularization and normalization follow the chosen sklearn head, not a
single common penalty convention. The Huber formula above uses the concomitant-scale objective before the
head's L2 penalty. The multi-quantile path shares a fitted
design, fits separate quantile heads and can apply cumulative-max
non-crossing correction. With log-link offset/exposure scale s, the rate
target is y/s and weights are transformed by s^(2-p). At prediction the
rate is multiplied by the supplied scale. See
[mathematical guarantees](guarantees.md) for what this identity does and
does not establish. The optional linear-only representation is a
restriction of the candidate family.

Implementation: `src/cerm/generalized_regression.py`, `src/cerm/objectives.py`.

## CERMMultiOutputRegressor: shared and independent continuous outputs

For a target matrix Y of n rows and K outputs, independent mode fits
one historical Ridge estimator per output by default. Shared mode
standardizes outputs and uses a weighted first principal-component
target for finite-state representation selection. It then fits a
multi-output Ridge head on the selected design Z:

```text
minimize sum_i a_i ||Y_i - b - Z_i W||_2^2 + alpha ||W||_F^2.
```

For fixed design this separates across output columns; the sharing is
in the learned representation, not an explicit joint response distribution.
Experimental shared-subspace selection uses several singular directions
above a screening edge, caps retained rank at six, and falls back to
independent fitting when no spike is retained. It does not accept sample
weights and its target-aware categorical bootstrap has additional
limitations. Multi-output regression does not yet provide native or
portable export.

Implementation: `src/cerm/multioutput_regression.py`.

## Private interpolated-state regression

For each numeric feature, a fitted local spline basis phi_j(x_j) replaces
a hard one-hot state. Constant features use a single constant basis.
The candidate design A concatenates unary, pair and optionally triple
tensor products. Interaction order k has factor w_k = 1/max(1,k-1).
For fixed knots, degree, order and positive alpha the head is ordinary
centered Ridge:

```text
D = H A, c = H y, H = I - 11^T/n
w* = argmin ||D w - c||_2^2 + alpha ||w||_2^2
b* = mean(y) - mean(A)^T w*
w* = (D^T D + alpha I)^(-1) D^T c
   = D^T (D D^T + alpha I)^(-1) c.
```

For two rows x,x', let g_j = phi_j(x_j) dot phi_j(x'_j). The uncentered
Gram entry is

```text
K(x,x') = sum_(k=1..order) w_k^2 e_k(g_1,...,g_d)
e_k = sum_(|S|=k) product_(j in S) g_j.
```

The elementary symmetric recurrence e_k <- e_k + g_j e_(k-1), updated
in descending k with e_0=1, computes all orders without materializing
the tensor design. Dual/primal selection uses the smaller bounded dense
system; larger systems use explicit sparse LSQR or optional implicit
local-support products. Shifted solvers reuse work across positive alpha
values. Certified variants use residual and outward score bounds; see
[interpolation notes](interpolation.md) for the full grid, conditional
machine arithmetic and fallback rules. Training-only validation chooses
the configuration; final refit and prediction are separate. The private
adaptive ordinary/interpolated gate adds another empirical selection step.

Implementation: `src/cerm/_internal/cerm_interpolated_regression.py`,
`src/cerm/_internal/cerm_interpolated_operator.py`,
`src/cerm/_internal/cerm_interpolated_certificate.py`.

## What these equations do not claim

The fixed-design objectives above have the stated mathematical structure.
The complete pipeline contains fitted encoders, discrete candidate grids,
validation, regularization choices and numerical convergence tolerances.
It is not globally convex in all of those choices. Neither a convex head
nor an exact program rewrite implies universal statistical superiority
over GBDT or other learners. Performance claims require independent
evidence under the [benchmark policy](benchmarking.md).
