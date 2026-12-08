# Structured adaptive regression and classification

These alpha models are opt-in alternatives for finite, dense numeric tables.
They use the newer structured representation research rather than replacing
the established default fused regressor or finite-state classifier.
Install with the normal CERM dependencies; no extra machine-learning package
is required. The kernels are optional C code, built locally on first use if
a compiler is available. Set `CERM_PERTURBATION_PYTHON=1` to force the
NumPy/SciPy reference path. Native and reference arithmetic can select
different structures on near ties.

## Usage

```python
from cerm import CERMStructuredRegressor, CERMAdaptiveClassifier

regressor = CERMStructuredRegressor(random_state=42).fit(X_reg, y_reg)
prediction = regressor.predict(X_reg_test)

classifier = CERMAdaptiveClassifier(random_state=42).fit(X_train, y_train)
probabilities = classifier.predict_proba(X_test)
labels = classifier.predict(X_test)

fast_classifier = CERMAdaptiveClassifier(strategy="fixed", random_state=42)
perturbed_classifier = CERMAdaptiveClassifier(strategy="logistic", random_state=42)
```

Use a pipeline to encode categorical features or impute missing values before
these estimators. Each accepts 20 or more training observations and up to 64
finite numeric features. Binary classification requires two distinct labels
with at least two samples of each. The classifier also accepts multiclass
labels and dense multilabel indicator matrices. Multi-output squared
regression and the additional regression losses below are reference paths.
Use the established estimators for typed, weighted or exportable models.
Both structured estimators support clone, fit, predict and sklearn scoring.
Their fitted state can be saved using trusted pickle/joblib; compatibility
of serialized objects across alpha versions is not promised. Portable
export, compiled deployment, sample weights, offsets and exposure are
not supported.

## Algorithms and choices

The single-output squared-loss Stage182 regressor expands a global and regional function dictionary
using conditional Gram statistics, sparse nested hat moments and Schur
solves. It selects residual correction views on the training holdout and
refines coefficients using a sampled-origin leave-one-out smoother.
The width and search budgets are fixed by the selected implementation.
The residual smoother can retain training coordinates, fitted values and
targets; serialized models must be treated as sensitive training-data
artifacts. Neighbor search has worst-case quadratic complexity, not a
uniform near-linear guarantee.

The binary classifier reuses the Stage186 initial basis compiler, skips its
unused regression coefficient refit, and optimizes a penalized logistic loss
using Stage188's adaptive-accuracy Newton/PCG solver. It offers three choices:

| Strategy | Purpose |
| --- | --- |
| histogram (default) | Stage191 guarded local histogram logit correction; a bounded number of one- and two-axis residual functions, without donor search. |
| fixed | Stage188 fixed structured dictionary and logistic head; fastest measured option on average. |
| logistic | Stage188 two-round conditional spline perturbation and joint logistic refits; additional representation search. |

The fixed and histogram strategies differ in their logistic regularization
selection path. Histogram uses an anchor fit at lambda 0.5, screens the other
two penalties by a Newton trial, and converges the selected alternative.
Histogram correction solves a small regularized Newton system using bin
gradient and curvature sums and accepts corrections only after guarded
inner validation improvement. The selected coefficients are recomputed on
all training observations. The decision to retain or reject a correction is
heuristic; it cannot guarantee improvement on unseen examples.

## Evidence and boundaries

The Stage182 research benchmark used 16 numerical regression datasets and
32 outer splits, with fixed CatBoost, LightGBM, XGBoost and HistGBDT
presets. Stage182 had paired geometric mean training CPU and RMSE ratios
0.806 and 0.924 to the earlier Stage108 adaptive regression model.
Relative to XGBoost 800 trees, the ratios were 0.427 and 0.970; relative
to CatBoost 800 trees, 0.249 and 1.012. The benchmark is not an equal
hyperparameter-optimization comparison, nor evidence of uniform superiority.

For binary classification, the Stage196 repeated comparison of 13 previously
used numerical datasets and 26 outer splits measured the following paired
geometric mean ratios to Stage188 logistic perturbation:

| Strategy | Fit CPU | Log loss | Arithmetic mean Log loss |
| --- | ---: | ---: | ---: |
| logistic | 1.000 | 1.0000 | 0.297696 |
| fixed | 0.476 | 1.0021 | 0.296472 |
| histogram | 0.539 | 0.9686 | 0.295925 |

This is why histogram is the recommended default within the new binary
estimator, rather than the more expensive nearest-neighbor correction or
the later hierarchical spline variants. On the six additional datasets
alone, the histogram improvement was smaller. The comparisons reused
development data, and no generalization or statistical noninferiority claim
is made. The integration replayed the original 32 regression and 26 binary
splits, matching the stored RMSE and Log loss values on the tested VM.
Original measurements and raw research data remain in the separate research
workspace; the public library does not ship benchmark data.

For fixed feature count, active width, search/iteration budgets and
histogram resolution, the binary histogram path has linear row accumulation
and at most sorting-related logarithmic factors in preprocessing. Existing
active Gram costs depend on width (quadratic construction, cubic direct
factorization). This is not a bound when those parameters grow with n.
No n-by-n donor search is required by the binary histogram path.

## Internal loss and coefficient solver interface

The new structured family shares a private coefficient-optimization layer.
This is not a new public estimator or a change in strategy selection.
The common `Loss` protocol defines pointwise loss (one contribution per
observation), summed value, an intercept initializer and the mapping from
raw scores to predictions. `SmoothScalarLoss` additionally supplies a
negative gradient and nonnegative diagonal curvature. Penalties are owned
by the solver, not by the loss.

For a fixed design A, raw score f = A beta and diagonal ridge Lambda,
the optimized criterion is the summed loss plus beta' Lambda beta / 2.
If r is the negative loss gradient and w the diagonal curvature, the
Newton system uses A' r - Lambda beta and A' diag(w) A + Lambda.
The scalar Newton solver applies that Hessian to vectors without
materializing it on every iteration. Adaptive PCG, previous curvature
preconditioners, Cholesky fallback and actual-objective line search are
retained. A small curvature floor is a solver safeguard, not a change in
the loss definition. Iteration limits remain, so this is not a universal
convergence guarantee.

- Squared loss is half squared error. Exact normal-moment solves, disjoint
  regional Schur elimination and the Stage182 sampled-LOO mixture are
  available directly from moments; no row-design reconstruction is needed.
- Binary logistic loss is Bernoulli negative log likelihood. The
  Stage188 Newton/PCG and direct fallback routes use the common loss
  interface. Stage191 keeps its specialized sparse bin-moment step and
  its historical floating-point curvature convention.
- Huber, log-link Poisson/Gamma/Tweedie, pinball quantile, coupled Softmax,
  independent multilabel logistic and multi-output squared losses now have
  working reference coefficient backends. The first derivative interface
  covers Huber and vector objectives; no diagonal approximation of the
  coupled Softmax Hessian is used.

The basis compiler and structure-selection policy remain specialized:
the binary initial compiler still uses its squared-loss warm start.
Regression retains its residual donor correction. The unified layer does
not replace these with a single dense solver. The additional loss families
below use a simpler shared-basis reference compiler. Loss-aware adaptive
structure selection, block curvature actions for Softmax, sample weights,
offsets and categorical preprocessing remain migration steps. Existing
legacy estimators and the default scalar squared/binary paths are retained.


## Reference generalized and shared-output heads (Stage199)

```python
from cerm import CERMStructuredRegressor, CERMAdaptiveClassifier

robust = CERMStructuredRegressor(loss="huber", huber_delta=1.0)
upper = CERMStructuredRegressor(loss="quantile", quantile=0.9)
interval = CERMStructuredRegressor(loss="multi_quantile", quantiles=(0.1, 0.5, 0.9))
count = CERMStructuredRegressor(loss="poisson")
positive = CERMStructuredRegressor(loss="gamma")
compound = CERMStructuredRegressor(loss="tweedie", tweedie_power=1.5)

# X is a numeric training matrix with at least two feature columns.
import numpy as np

y_classes = np.digitize(X[:, 0], [-0.5, 0.5])
Y_binary_indicators = np.column_stack([X[:, 0] > 0, X[:, 1] > 0]).astype(int)
Y_continuous = np.column_stack([X[:, 0] + X[:, 1], X[:, 0] ** 2])
multiclass = CERMAdaptiveClassifier().fit(X, y_classes)
multilabel = CERMAdaptiveClassifier().fit(X, Y_binary_indicators)
multioutput = CERMStructuredRegressor().fit(X, Y_continuous)
```

A single shared design is built using the structured Recipes grammar
(raw/rank features, hinges and quadratic interactions). A standardized
multi-output ridge pilot screens a bounded pool by the aggregate residual
signal across outputs. At most 32 extra recipes are selected from up to
1024 training pilot rows. The final coefficient matrix is p-by-K; there
is no independent CERM representation fit for every output. Scalar
log-link losses use log1p(y) only for representation screening, not for
the optimized likelihood. The new compiler is deliberately simpler than
Stage182/188/191: it does not yet perform their regional refinement or
loss-specific adaptive function growth. All rows supplied to fit are
training rows; no validation/test labels enter the fit.

| Task | Reference coefficient solver |
| --- | --- |
| Huber | Exact gradient L-BFGS; delta in original target units |
| Quantile | ADMM on nonsmooth pinball plus diagonal ridge |
| Multi-quantile | One ADMM head per quantile, one shared basis and Gram |
| Poisson, Gamma, Tweedie | Log link and exact derivative adaptive Newton with direct/gradient fallback |
| Multiclass | Joint Softmax negative log likelihood, L-BFGS |
| Multilabel | Sum of independent Bernoulli log likelihoods on shared coefficients, L-BFGS |
| Multi-output squared | One Gram factorization, multiple right-hand sides |

The reference heads currently use a fixed diagonal ridge of 0.5 on
non-intercept coefficients and 1e-6 on intercepts. Huber uses a fixed
absolute delta (not the older generalized estimator's scale-relative
epsilon). Poisson and compound Tweedie allow nonnegative real targets,
including zero; Gamma requires strictly positive targets. Tweedie powers
are restricted to [1, 2]. Predictions use a log link with an exponent
range safeguard; the fitted objective itself is not clipped.
Multi-quantile prediction is (n_samples, n_quantiles) in increasing
quantile order; optional cumulative maximum enforces noncrossing at
prediction time, not through a jointly constrained training problem.
Its score is negative average pinball loss; other regression scores are
R2. Multi-output targets are supported for squared regression only.

For multiclass, predict_proba is a normalized class-probability matrix
in classes_ order. For multilabel, predict_proba returns positive-class
probabilities per label column (not a row-normalized distribution);
predict thresholds at 0.5, and score is subset accuracy. Constant label
columns are allowed. Multiclass/multilabel dispatch to the reference
head independent of the binary strategy constructor option. The actual
route is reported as shared_basis in fit_diagnostics_.

Convergence diagnostics are stored in fit_diagnostics_; an iteration
limit may return a finite approximate solution with ConvergenceWarning.
Nonsmooth ADMM checks primal and dual residuals. Full vector curvature,
multi-quantile joint training, automatic regularization selection,
native/portable export, sample weights, offsets/exposure, typed inputs,
conditional residual distributions, and equal-budget accuracy/speed
benchmarks remain future work. These are initial functional alternatives,
not proven replacements for the legacy engines.
