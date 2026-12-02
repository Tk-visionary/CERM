# Mathematical guarantees and their boundaries

CERM combines statistical model selection, finite-state program construction,
numerical optimization and deployment. A guarantee about one layer does not
automatically extend to another. The following ledger distinguishes mathematical
identities, conditional numerical certificates, API contracts and empirical
evidence. It describes the source checkout; private research modes are not
part of the public API. See [model algorithms](model_algorithms.md) for notation
and [interpolation notes](interpolation.md) for the numerical proof details.

## Guarantee ledger

| ID | Scope and conclusion | Necessary conditions | Boundary or failure behavior |
|---|---|---|---|
| G1 | Fixed-state additive table/graph transformations preserve the real-arithmetic predictor. | Same fitted adapter, states, coefficients and legal rewrite. | Floating evaluation order may change rounding; tested tolerances, not universal bitwise equality. |
| G2 | Binary int16 table quantization has a logit-error bound and a probability-error bound of one quarter of it. | Supported graph, same input states and table indices, all contributing table errors included. | Does not cover training, schema changes, float32, multiclass softmax or arbitrary compiler rounding. |
| G3 | Nonnegative integer-frequency weights reproduce the specified weighted sums, quantile and MI primitives at fixed data/representation. | Matching frequency semantics, positive total weight; supported adapters and fixed splits/structure. | No whole-estimator replication guarantee; unsupported weighted combinations raise errors. |
| G4 | Monotone residual-survival projection produces a non-increasing sequence at fitted thresholds. | Opt-in projection, finite fitted residual head and ordered thresholds. | Not calibrated probabilities, not a censored-survival estimator; mean-only has no fitted distribution. |
| G5 | Fused unweighted ordinal pair screening certifies mathematical top-k membership. | Supported counts, ordinal threshold labels, bounded integer arithmetic and strict separation. | Ambiguity, unsupported weights or budgets: exhaustive floating ranking; not bitwise ranking or risk guarantee. |
| G6 | Primal and dual Ridge residual bounds enclose coefficient error in exact arithmetic. | Fixed represented design, positive regularization, unpenalized intercept eliminated by centering. | Approximate solve residual alone is not a machine certificate; unbounded/nonfinite computations are unavailable. |
| G7 | Verified interpolation score intervals and strict winner separation certify finite-grid selection. | Checked binary64 prerequisites, canonical supported weights, outward intervals, all candidate bounds included. | Missing bounds cannot prune; overlapping scores do not prove a unique winner. No guarantee about external risk. |
| G8 | Matrix-free refit coefficient/intercept error bounds. | Selected implicit refit, supported local-table certificate, positive shift. | Bounds may be large or unavailable; do not claim exact fitted coefficients. |
| G9 | Log-link offset/exposure transforms preserve the scaled deviance objective. | Finite positive scale, valid response domain, matching weights and fixed loss/head design. | Does not ensure same adaptive representation or regularization normalization when fitting other datasets. |
| G10 | Fixed-schema artifact integrity verification detects missing or altered recorded artifacts. | Supported manifest, contained paths, required hashes/byte counts, trusted artifact origin for loading. | Checksums do not authenticate publishers; joblib/native packages are executable artifacts. |
| G11 | Selection gates, cache prefilter, one-standard-error choice and benchmark comparisons. | Defined train/validation splits, budgets, metrics and applicable options. | Empirical/model-selection procedures, not universal optimality or generalization theorems. |

## Proof sketches and numerical scope

### G1 and G2: table algebra and quantization

For a fixed binary program, write its logit as an intercept plus contributions
of unary, pair and conditional tables. A legal composition replaces terms by
their algebraic sum at the same state indices. Common-subexpression elimination
shares the same value; it does not refit a coefficient. Real-arithmetic
equivalence therefore follows by substitution. Accumulation order, floating
point casts and native compiler differences are separate numerical concerns.

If table t has maximum absolute reconstruction error e_t, the triangle
inequality gives:

```text
|z_quantized(x) - z(x)| <= E = sum_t e_t
|sigmoid(z_quantized(x)) - sigmoid(z(x))| <= E/4
```

The second inequality uses sigmoid'(z) = sigmoid(z)(1-sigmoid(z)) <= 1/4
and the mean-value theorem. A component representation counts every component
table; a dense/sparse pair contributes at most once. This is the analytical
table-error model exported by the binary quantizer, not an outward-certified
bound for all arithmetic in the native execution. Float32 uses empirical
calibration rather than this int16 claim.

Implementation: `src/cerm/_internal/cerm_graph_quantization.py`,
`src/cerm/program.py`. Evidence: `tests/test_public_api.py` and
`tests/test_package_hardening.py` (int16 analytical-bound test).

### G3 and G4: weights and residual survival

A row of integer mass m contributes m copies to an additive count, loss or
histogram; the frequency-weighted primitive implements the corresponding
counting rule. Real-valued weights use a weighted empirical measure instead.
Adaptive splits and weighted objectives have their own normalization; do not
infer equivalence of whole fits. See [task support](tasks.md) and
[fused regression](fused_regression.md).

Projection of a fitted residual survival vector p onto the closed convex cone
of non-increasing sequences solves the equal-weight least-squares problem

```text
minimize sum_j (q_j - p_j)^2
subject to q_1 >= q_2 >= ... >= q_T.
```

Pool-adjacent-violators merges adjacent violating blocks. For probabilities in
[0,1], each block average remains in [0,1]. The resulting vector is
non-increasing at those thresholds, irrespective of the training objective.
It need not be calibrated or identify a continuous distribution outside the
fitted interval. The baseline-only branch does not have such a fitted head.

Evidence: `tests/test_weighted_nested_representation.py`,
`tests/test_fused_regression_typed_weight.py`,
`tests/test_fused_regression_semantic_export.py`, and
`tests/test_phase2_distribution.py` (isotonic projection and parity).

### G5: entropy screening

For a binary threshold label Y, pair states A,B have incremental gain

```text
G = I((A,B);Y) - max(I(A;Y), I(B;Y))
  = min(H(Y|A), H(Y|B)) - H(Y|A,B).
```

The chord of concave binary entropy is a lower bound between its endpoints.
A marginal conditional-entropy upper bound minus the joint lower bound gives
an upper bound for G. The mean over ordinal thresholds preserves these bounds.
Outward integer count-log enclosures refine uncertain comparisons. If the
lowest selected lower endpoint is strictly above every excluded upper
endpoint, top-k membership for the represented criterion follows. This is
not a global optimum over all possible feature interactions.

The default classifier's Newton/pair/block ranking and cache search proxy
are different criteria, not covered by this certificate. See
[fused regression](fused_regression.md) for the exact supported domain and
fallbacks. Evidence: `tests/test_phase3_training.py`.

### G6–G8: Ridge and represented-grid certificates

Let D be the centered design, c the centered response, alpha > 0, and w*
the unique minimizer of squared error plus alpha times squared coefficient
norm. For a primal proposal w and dual proposal u define

```text
r_p = (D^T D + alpha I) w - D^T c
r_d = c - (D D^T + alpha I) u
||w - w*||_2 <= ||r_p||_2 / alpha
||D^T u - w*||_2 <= ||r_d||_2 / (2 sqrt(alpha)).
```

The first bound uses the smallest eigenvalue of the regularized Hessian
being at least alpha. The second uses a singular-value decomposition:
sigma/(sigma^2 + alpha) <= 1/(2 sqrt(alpha)) for sigma >= 0. Neither
requires the numerical proposal to be a converged solution.

For validation rows V centered using the training mean, the reverse triangle
inequality implies

```text
|RMSE(w) - RMSE(w*)| <= ||V||_F / sqrt(n_valid) * ||w - w*||_2.
```

For an intercept proposal b and training feature mean mu, the exact optimal
intercept b* = mean(y) - mu^T w* satisfies

```text
|b - b*| <= |b - (mean(y) - mu^T w)| + ||mu||_2 * ||w-w*||_2.
```

The training RMS uncentered row norm bounds ||mu||_2 by Jensen. This is the
basis of the matrix-free refit enclosure.

For a represented nonzero validation direction v, Cauchy-Schwarz also
gives a one-sided validation-aware bound:

```text
RMSE(w*) >= max(0, (v^T d - ||V^T v|| epsilon) / (sqrt(m) ||v||))
```

Here d is the validation residual of the proposal and epsilon bounds
its coefficient error. The adaptive matrix-free verifier encloses the
inner product and adjoint independently, intersects this bound with
the centered row-norm estimate, and only eliminates a candidate under
strict interval separation. Landmark approximations never authorize
pruning by themselves. The complete grid must certify a unique winner
or the numerical full-grid fallback is used. See
[adaptive interpolation notes](interpolation.md).

In the private certified solvers, outward binary64 arithmetic encloses the
represented design's dot products, residuals, norms and validation score.
The checked native local-table and Gram routes have different exponent,
support and operation-count budgets. Unsupported arithmetic produces no
finite certificate. See [interpolation notes](interpolation.md) for exact
budgets, SIMD reduction paths and fallback semantics; the older heuristic
Krylov modes do not satisfy the same machine-arithmetic contract.

A grid candidate j is safely excluded only if its lower bound L_j exceeds
a valid incumbent upper bound U_i. A strict winner i requires U_i < L_j for
every other candidate. Otherwise the guarded numerical selection remains
a numerical result. This certificate concerns the exact tensor products of
already represented spline weights and supplied targets/penalties, not knot
fitting error, the true data-generating process or all floating predictions.
A refit certificate, when available, is separate from candidate selection.

Evidence: `tests/test_interpolated_certificate.py` checks rational ground
truth, ties, unavailable rounding, refit error and scalar/SIMD enclosures.
These finite tests support the implementation; they are not a machine-checked
proof of the compiler or all IEEE environments.

### G9: generalized objectives

For a log-link Tweedie unit deviance d_p, positive scaling s gives
d_p(s y, s mu) = s^(2-p) d_p(y,mu). This follows by substituting into the
power deviance formula (and the limiting Poisson and Gamma forms).
Thus fitting a rate y/s with weight multiplied by s^(2-p) implements the
scaled data-loss transformation. The combined scale is exposure * exp(offset).
Poisson uses p=1 and Gamma uses p=2. A loss/head solver's normalization and
regularization, and the preceding learned representation, must be accounted
for separately. See [task support](tasks.md).

Evidence: `tests/test_generalized_regression.py`.

### G10 and G11: security and empirical decisions

`verify_export` checks the supported manifest and recorded files; it does
not prove that their contents are safe to execute. See [security](security.md).
Validation RMSE/log-loss, regularized objectives, parsimony rules, adaptive
representations, and HPO proxies are distinct from the preceding exact
identities. Independent held-out evidence is needed for claims about
generalization or performance. See [benchmark policy](benchmarking.md).

## Evidence index

The references below identify executable regression tests for the ledger.
A test demonstrates the covered cases; it does not replace the assumptions
or mathematical arguments above. The documentation check verifies that
these files and test names still exist.

| ID | Representative executable evidence |
|---|---|
| G1 | `tests/test_public_api.py::test_semantic_and_optimized_program_are_equivalent` |
| G2 | `tests/test_package_hardening.py::test_optimized_program_is_cached_and_int16_compiles` |
| G3 | `tests/test_weighted_nested_representation.py::test_frequency_quantile_matches_explicit_integer_replication` |
| G4 | `tests/test_phase2_distribution.py::test_isotonic_projection_matches_reference` |
| G5 | `tests/test_phase3_training.py::test_screened_ranking_matches_exhaustive` |
| G6 | `tests/test_interpolated_certificate.py::test_ridge_bounds_contain_exact_rational_optimum` |
| G7 | `tests/test_interpolated_certificate.py::test_verified_screening_matches_full_grid_and_separates_winner` |
| G8 | `tests/test_interpolated_certificate.py::test_implicit_refit_error_encloses_exact_coefficients_and_intercept` |
| G9 | `tests/test_documented_math.py::test_log_link_deviance_scale_identity` |
| G10 | `tests/test_phase1_hardening.py::test_export_rejects_parent_absolute_missing_hash_and_symlink` |
| G11 | `tests/test_search.py::test_exhaustive_search_evaluates_all_candidates` |

Additional failure-path coverage includes
`tests/test_interpolated_certificate.py::test_equal_scores_do_not_authorize_strict_winner`,
`tests/test_interpolated_certificate.py::test_rounding_unavailable_forces_full_grid`,
and `tests/test_phase1_hardening.py::test_validation_encoding_independent_of_held_targets`.
