# Current mathematical and numerical guarantees

These statements apply to the structured engine only. The historical
finite-state and fused-engine guarantees are preserved in the immutable
[Stage204 source snapshot](https://github.com/Tk-visionary/CERM/tree/0420094ffae4363c54094295f176bd27a7bb8dce/docs).
They are not claims about the current library.

| ID | Scope | Conditions and boundaries |
|---|---|---|
| G1 | Log-link target/weight transform preserves the penalized objective up to a target-only constant. | Positive representable scale, Tweedie power in [1,2], valid response domain, fixed representation and penalty. |
| G2 | Weighted coefficient fitting uses the weighted loss; zero-weight rows are excluded. | Finite nonnegative weights and positive total; adaptive fits need not equal row replication. |
| G3 | Marginal empirical CDFs are monotone and their inverse quantiles are ordered. | Fitted positive reference mass; no universal conditional-distribution consistency claim. |
| G4 | Split-conformal maximum-score rectangles have nominal whole-vector marginal coverage. | Independent reference fit; exchangeable calibration/test rows, fixed score function, correct finite-sample rank. Not conditional coverage. |
| G5 | Importance split-conformal targets a shifted population. | Known density ratio, absolute continuity, invariant conditional response law, independent source calibration and target test; query atom at infinity. Arbitrary or estimated weights do not provide this guarantee. |
| G6 | Portable evaluation preserves the fitted mathematical function. | Same supported representation, metadata and numerical conventions. Same-stack array equality is tested, not universal bitwise equality. |
| G7 | Portable checksum detects accidental state corruption. | Supported schema and digest; no authenticity, privacy or adversarial-resource guarantee. |

## Proof sketches

For G1, with scale s > 0, the Tweedie half-deviance satisfies
D_p(y,s*mu) = s^(2-p) D_p(y/s,mu). Replace response y by y/s and
weight w by w*s^(2-p); keep the coefficient penalty. Identity-link
losses translate the target by the known offset instead.

For G2, the reference loss is a sum of observation-weighted pointwise
losses and a separate coefficient penalty. Zero weights have no
contribution; removal before structure selection is part of the API
contract. This is not an equivalence of adaptive holdouts under
integer-frequency replication.

For G3, a convex combination of weighted empirical CDFs with nonnegative
weights summing to one is again a CDF. Its generalized inverse is
nondecreasing in the requested probability.

For G4, the event that each output lies in its inflated interval is
equivalent to a maximum standardized residual score being no larger
than the calibrated rank. Exchangeability of the scalar scores gives
the finite-sample rank bound with ceil((m+1)*coverage), using infinity
if the rank exceeds m. For G5 the weighted rank includes the query's
density ratio at infinity; see the precise assumptions and reference
in [architecture](architecture.md).

G6 is equivalence of fixed evaluation formulas, not equivalence of
different adaptive training algorithms. G7 uses SHA-256 for integrity
checking; a party able to alter the model can also recompute its hash.

## Executable witnesses

These tests support the stated scope; they do not constitute a formal
proof of generalization or a comprehensive security audit.

| ID | Representative test |
|---|---|
| G1 | `tests/test_documented_math.py::test_log_link_deviance_scale_identity` |
| G2 | `tests/test_structured_migration.py::test_weighted_public_route_and_zero_rows` |
| G3 | `tests/test_structured_vector_distribution.py::test_weighted_ecdf_exact_support_ties_and_zero` |
| G4 | `tests/test_structured_vector_distribution.py::test_vector_cdf_intervals_against_direct_oracles` |
| G5 | `tests/test_structured_vector_distribution.py::test_weighted_rank_oracle` |
| G6 | `tests/test_structured_portable.py::test_all_frozen_recipe_primitives` |
| G7 | `tests/test_structured_portable.py::test_bad_portable_format_rejected` |
