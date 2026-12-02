# Adaptive perturbation regression

This alpha estimator is independent of the existing fused finite-state
regressor. It supports dense finite numeric arrays and numeric DataFrames,
one continuous target, at least five fit rows and at most 64 input features.
DataFrame feature names must match sklearn's fitted schema (including order).
Preprocess categorical values and missing values externally. Sample weights,
multi-output targets, sparse input, portable programs, native prediction export
and the existing finite-state inspection/HPO convenience helpers are not
supported for this estimator. The usual sklearn constructor, clone, fit,
predict, score, and get/set_params interfaces are supported.

```python
from cerm import CERMAdaptiveRegressor

model = CERMAdaptiveRegressor(random_state=42)
experimental = CERMAdaptiveRegressor(
    local_refinement=True, max_regions=256, random_state=42
)
```

## Algorithm and scope

An inner holdout selects the additive raw/rank spline parent, two shortlisted
one/two-dimensional nested spline spaces, optional disjoint affine regions,
and up to four supervised projection splines. Training-only histogram
statistics screen candidate subspaces. The chosen functions are refitted
jointly with ridge regularization, using finest-grid coordinate transfer.
The hierarchical regularizer is kept in hierarchical coordinates.
A selected distance-weighted donor predicts a correction from training
residuals. It retains its low-dimensional donor coordinates and residuals.

Experimental local refinement grows a training-only conditional-slope tree
at 16/64/256 leaf checkpoints and uses a fixed-parent validation proxy to
decide whether to continue. Shortlisted fields are solved jointly with the
backbone using local Schur elimination; unchanged leaf contributions are
reused during candidate comparison. The guard can miss fine-only signal.
Local refinement is skipped above 32 features or below 256 inner training
rows. No unconditional accuracy improvement or exact exhaustive selection
claim is made. Local bases may be discontinuous at region boundaries.

After selection, all fit rows are used for coefficient estimation and the
coordinate geometry is recalculated only on fit rows. Prediction evaluates
stored coefficients and transformations; it does not refit. The donor tree
is also retained rather than recreated on every predict call.
`structure_`, `donor_structure_`, `local_structure_`, and
`fit_diagnostics_` record the chosen configuration and selection diagnostics.
They are alpha metadata and should not be mutated.

## Native kernels and portability

On POSIX systems with a C compiler, packaged C sources are compiled lazily
in a private temporary directory at first use. No native compilation occurs
at import, no source is downloaded, and the installed package is not modified.
Missing compiler or compilation failure uses a NumPy/SciPy implementation.
Set the environment variable `CERM_PERTURBATION_PYTHON=1` before fitting to
force the fallback. Floating-point summation order can differ between backends.
The fit and predict paths request a scoped single BLAS thread; concurrency
and runtime depend on the environment. Cross-platform native behavior has not
yet been established by this integration.

Use trusted joblib/pickle serialization. Loading arbitrary pickle artifacts
is unsafe. Models with a donor retain row-level residuals and coordinates,
so treat serialized models as potentially sensitive training artifacts.
Prediction without a donor uses learned geometry and coefficients only.

## Validation evidence and limitations

The research reference for the default is Stage108, and Stage116 for local
refinement. On the eight previously studied numeric data sources (20 fixed
outer splits across two seeds, 40 route/split comparisons), the integrated
default reproduced all reference predictions bitwise. The experimental
route matched selected structures and predictions within numerical precision
(maximum absolute difference approximately 3.26e-13). These are migration
checks against existing research evidence, not independent generalization tests.

The reference Stage116 confirmation averaged normalized RMSE 0.546367 versus
0.547371 for Stage108, at 3.388 versus 2.742 CPU seconds summed over ten splits
and averaged over two cohorts. The synthetic conditional-coefficient tests
showed a stronger accuracy benefit but are not representative of every real
dataset. The experimental option is therefore disabled by default. Timings
are from the research reference, not a portable package performance guarantee.
The new stored-state predictor and optional native compilation have separate
costs. No comparison with TabPFN or fresh GBDT tuning is asserted here.
