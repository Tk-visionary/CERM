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

fit(X,y,sample_weight=None) fits a scalar or allowed multi-output target.
predict(X) returns one-dimensional predictions for scalar regression,
or a matrix for multiple outputs/quantiles. score returns R2 except for
multi-quantile, which uses negative mean pinball loss.

For scalar predictions, fit the point model first and then call
calibrate_distribution(X_cal,y_cal,conditional=True,calibration_fraction=0.5)
on independent held-out data. Both internal partitions need at least 20 rows.
This leaves point predictions unchanged. The fitted distribution methods are:

| Method | Return |
| --- | --- |
| predict_residual_cdf(X, thresholds=None) | Signed residual CDF, shape (n, grid size). |
| predict_survival(X, thresholds=None) | One minus signed residual CDF (not censored survival). |
| predict_distribution(X, thresholds) | Response CDF at specified finite thresholds. |
| predict_quantiles(X, quantiles=(0.1,0.5,0.9)) | Response quantiles, shape (n, number of levels), in requested order. |
| predict_interval(X, coverage=0.9) | Split-conformal marginal prediction intervals, shape (n,2). |

residual_thresholds_ stores the default residual grid and
distribution_diagnostics_ reports reference/conformal sizes, chosen
conditioning axis (-2 global, -1 point prediction, otherwise adapted
column index), and group sizes. Refit invalidates calibration. For very
high requested coverage the interval can be unbounded. See
[architecture](architecture.md) for the statistical assumptions.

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
supported domains and shapes. Legacy methods and constructor parameters
are not silently translated; see [migration](legacy.md).
