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
coefficient solver, adapted width and available convergence diagnostics.
Nonuniform weights and vector losses use the reference compiler.
Both estimators support sklearn clone/get_params/set_params, trusted
pickle/joblib persistence and metadata routing where sklearn exposes it.
The [task matrix](tasks.md) and [limitations](limitations.md) describe
supported domains and shapes. Legacy methods and constructor parameters
are not silently translated; see [migration](legacy.md).
