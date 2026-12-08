# Structured adaptive regression and binary classification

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
finite numeric features. Classification requires exactly two distinct labels
with at least two samples of each. Use the established CERMClassifier for
multiclass or weighted classification and the established CERMRegressor for
typed, weighted or exportable regression. Both new estimators support clone,
fit, predict and sklearn scoring; the classifier supports probabilities and
binary log odds. Their fitted state can be saved using trusted pickle/joblib.
They do not support portable program export, compiled deployment, sample
weights or multi-output training.

## Algorithms and choices

The Stage182 regressor expands a global and regional function dictionary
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
- The generic scalar coefficient solver is also tested using a test-only
  Poisson loss implementation against an independent BFGS solve. This does
  not expose a new Poisson estimator or establish its predictive quality.

The basis compiler and structure-selection policy remain specialized:
the binary initial compiler still uses its squared-loss warm start.
Regression retains its residual donor correction. The unified layer does
not replace these with a single dense solver. Future coupled-output losses
(such as softmax) need block curvature actions and a vector-head solver;
multilabel/multi-output, nonsmooth quantile optimization, sample weights,
offsets and categorical preprocessing are separate migration steps.
Existing public constructors and legacy estimators are unchanged.
