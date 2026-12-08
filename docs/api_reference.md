# API reference

The primary classes are CERMRegressor and CERMClassifier.
CERMStructuredRegressor and CERMAdaptiveClassifier retain the preceding
structured estimator names and equivalent constructor signatures.
See the generated [signature inventory](public_api_contract.md).

## CERMRegressor

<!-- CERM-PARAMETERS:CERMRegressor:START -->
| Parameter | Meaning |
| --- | --- |
| `random_state` | Nonnegative deterministic integer seed; default 0. |
| `loss` | squared (default), huber, quantile, multi_quantile, poisson, gamma, tweedie. |
| `huber_delta` | Positive transition in original target units; default 1. |
| `quantile` | Quantile in (0,1); default 0.5. |
| `quantiles` | Distinct levels in (0,1), sorted; default (0.1,0.5,0.9). |
| `non_crossing` | cumulative_max (default) or none, for multi-quantile prediction. |
| `tweedie_power` | Power in [1,2]; default 1.5. |
<!-- CERM-PARAMETERS:CERMRegressor:END -->

fit(X,y,sample_weight=None,offset=None,exposure=None) fits a scalar
or allowed multi-output target. predict(X,offset=None,exposure=None)
returns one-dimensional predictions for scalar regression, or a matrix
for multiple outputs/quantiles. score returns R2 except for multi-quantile,
which uses negative mean pinball loss; it accepts keyword offset/exposure.

Offset is a known additive predictor on the identity scale for squared,
Huber and quantile losses, or the log-mean scale for Poisson/Gamma/Tweedie.
Exposure is Poisson-only, strictly positive, and enters as log(exposure)
on the predictor scale. Both accept a finite scalar or length-n vector;
squared multi-output offset also accepts an n-by-K matrix. Supply the
metadata for each new batch. Defaults are zero offset and unit exposure,
so predict(X) returns the fitted baseline function (unit-exposure rate
for Poisson), not the training-row total. These terms are not learned
features. Training transformations preserve the coefficient objective
and penalty; nonrepresentable transformed targets or weights are rejected.
The existing log-link prediction exponent safeguard remains in effect.

For scalar or multi-output squared regression, fit the point model first
and call calibrate_distribution(X_cal, y_cal, conditional=True,
calibration_fraction=0.5, sample_weight=None, weight_mode="reference",
offset=None, exposure=None) on
independent held-out data. Multi-quantile training heads are not supported
by residual calibration. Both internal partitions need at least 20 rows;
the reference part needs at least 20 positive-weight rows. Calibration
leaves point predictions unchanged.

| Method | Return for scalar / K-output regression |
| --- | --- |
| predict_residual_cdf(X, thresholds=None) | Signed residual CDF, (n,G) / (n,K,G). |
| predict_survival(X, thresholds=None) | One minus residual CDF (not censored survival). |
| predict_distribution(X, thresholds) | Marginal response CDF, (n,G) / (n,K,G). |
| predict_quantiles(X, quantiles=(0.1,0.5,0.9)) | Response quantiles, (n,Q) / (n,K,Q), in requested order. |
| predict_interval(X, coverage=0.9, simultaneous=False, test_weight=None) | Prediction bounds, (n,2) / (n,K,2). |

All distribution prediction methods accept keyword offset/exposure.
Calibration and prediction use signed residuals on the supplied response
scale (for Poisson, total counts, not rates). Supply the appropriate
metadata in both calls. Residual distributions are not automatically
rescaled when exposure changes; ordinary exchangeability and importance
calibration assumptions apply to the full observation, including known
terms. This is not a parametric Poisson predictive distribution.

G is grid size and Q is number of requested quantiles. A multi-output grid
may be shared (one-dimensional) or specified per output (K,G).
residual_thresholds_ stores the default residual grid: a scalar-model
vector or a K-by-101 grid (ties may be repeated). Default scalar unweighted
grid behavior is unchanged. The multi-output CDFs are marginals, not a
joint CDF. With simultaneous=False, coverage is calibrated separately for
each output. With simultaneous=True, one maximum-score calibration gives
a simultaneous rectangular prediction region for the entire output
vector. It does not claim conditional coverage or simultaneous coverage
across several different test rows.

Calibration sample_weight is independent of the training sample_weight.
The default weight_mode="reference" uses nonnegative finite weights only
in the reference distribution, including stratum selection and empirical
CDFs. All conformal rows, even zero-weight ones, retain equal rank weight.
This supports ordinary marginal coverage under exchangeability when the
reference fit is independent of conformal/test rows. Arbitrary reference
weights do not change the population to which this guarantee applies.

Use weight_mode="importance" only when sample_weight gives known
target/source covariate density ratios (up to a common positive factor).
Supply positive test_weight density ratios on every predict_interval call
(a scalar or length-n vector, in the same units as calibration weights).
The weighted conformal quantile includes the query atom at infinity.
A requested rank beyond the available finite mass yields unbounded
endpoints; this is intentional. Estimated density ratios or arbitrary
importance weights do not automatically have finite-sample coverage.

distribution_diagnostics_ reports partition sizes, chosen conditioning
axis (-2 global, -1 point prediction, otherwise adapted column index),
prediction_column for the selected output prediction, group sizes,
weight mode and available effective sample sizes. Refit invalidates
calibration. See [architecture](architecture.md) for precise assumptions.

## CERMClassifier

<!-- CERM-PARAMETERS:CERMClassifier:START -->
| Parameter | Meaning |
| --- | --- |
| `strategy` | histogram (default), fixed or logistic; used for unweighted binary training. |
| `random_state` | Nonnegative deterministic integer seed; default 0. |
<!-- CERM-PARAMETERS:CERMClassifier:END -->

fit accepts one-dimensional binary or multiclass labels, or a dense
two-dimensional 0/1 indicator target with multiple label columns.
predict returns original labels or indicators. predict_proba returns
class probabilities in classes_ order, or positive probabilities per
multilabel column (not a row-normalized distribution). decision_function
returns binary log odds, multiclass raw logits or per-label log odds.
score returns accuracy (subset accuracy for multilabel).

## Common fitted state

n_features_in_ and, for named DataFrame inputs, feature_names_in_ describe
the raw input. fit_diagnostics_ reports the selected engine, loss,
coefficient solver, adapted/active widths and available convergence diagnostics.
Wide input uses wide_screen diagnostics (selected adapted-column indices,
projection count, pilot size and gains).
Nonuniform weights and vector losses use the reference compiler.
Both estimators support sklearn clone/get_params/set_params, trusted
pickle/joblib persistence and metadata routing where sklearn exposes it.
The [task matrix](tasks.md) and [limitations](limitations.md) describe
supported domains and shapes. Historical methods and constructor parameters
are not silently translated; see the migration notes below.


## Portable inference

Both primary estimators and their structured compatibility names expose
export(path). It atomically writes one versioned data-only file and returns
a pathlib.Path. The extension .cerm is a convention; no directory, pickle,
native shared library, or serialized training object is required.

load_portable(path), exported from cerm, returns an inference-only
regressor or classifier, not a trainable sklearn estimator. It exposes
predict, plus predict_proba/decision_function for classification.
A calibrated regressor retains the residual CDF, survival, quantile and
interval prediction methods, including the offset, exposure, simultaneous
and test_weight options. An uncalibrated artifact cannot provide prediction
intervals or be calibrated after loading. Export again after calibrating
or refitting the training estimator.

Numeric feature positions and fitted string column names are retained.
String, boolean, integer and finite real labels and scalar categories
are supported; nonprimitive object categories (timestamps, custom objects,
etc.) and unsigned integer arrays above int64 range are not supported by
format v1. Output label values are preserved; exact original array dtype
is not part of the format contract. Input width and named-column order
are checked. Float arrays are stored as little-endian float64; integer
arrays as int64. The loader checks the version, digest, data types, sizes,
and fixed inference instruction set. The SHA-256 digest is not a
signature or authentication mechanism. Trust the source of any model.

For an inference-only deployment, build the small Python runtime archive
from the same source revision:

```bash
python scripts/build_portable_runtime.py runtime.zip
```

Place runtime.zip on PYTHONPATH in an isolated environment with NumPy,
SciPy, pandas and threadpoolctl installed (requirements.txt in the zip).
Do not mix it with a different installed CERM version. The archive
contains no sklearn estimators, training solvers, C compiler or legacy
engine. Ordinary CERM wheels still declare training dependencies.
The portable representation is not ONNX, a C/C++ ABI, or the former
finite-state portable program format. Cross-version migration beyond
format v1 is not yet established. See [architecture](architecture.md)
and [limitations](limitations.md).


## Migration from older engines

Stage205 removes the historical finite-state classifier, fused residual
regressor, previous perturbation/ridge/generalized/multi-task engines
and their private implementation modules. Use the primary classes
for every supported task:

| Former usage | Current usage |
| --- | --- |
| CERMFusedRegressor / CERMRidgeRegressor / CERMAdaptiveRegressor | CERMRegressor() |
| CERMGeneralizedRegressor | CERMRegressor(loss=...) |
| CERMMultiOutputRegressor | CERMRegressor().fit(X, Y) |
| CERMMultiLabelClassifier | CERMClassifier().fit(X, Y) |
| CERMSearchCV | sklearn.model_selection.GridSearchCV with current parameters |

CERMStructuredRegressor and CERMAdaptiveClassifier still name the
structured implementations. Old constructor options and private
inspection/compilation methods are not translated. The old cerm.legacy
namespace and historical class imports no longer exist. Use the
[Stage204 source snapshot](https://github.com/Tk-visionary/CERM/tree/0420094ffae4363c54094295f176bd27a7bb8dce)
in a separate environment for old fitted objects and historical export
formats. No automatic model conversion is claimed: retrain on original
data and export a new portable v1 model. The Stage204 structured
portable format and primary estimator signatures are unchanged.
