# Task support

| Task | Entry point | Reference solver / optimized path |
| --- | --- | --- |
| Scalar squared regression | CERMRegressor() | Stage182 adaptive regional basis and quadratic moments |
| Binary classification | CERMClassifier() | Stage188 logistic Newton/PCG and Stage191 histogram correction |
| Multiclass | CERMClassifier() | Shared basis, joint Softmax L-BFGS |
| Multilabel | CERMClassifier() | Shared basis, independent Bernoulli objectives |
| Multi-output squared | CERMRegressor() | Shared Gram with multiple right-hand sides |
| Huber | loss="huber" | Exact gradient L-BFGS |
| Quantile | loss="quantile" | Exact pinball objective, ADMM |
| Multi-quantile | loss="multi_quantile" | Separate ADMM heads, shared basis/Gram |
| Poisson | loss="poisson" | Log link, adaptive Newton/PCG |
| Gamma | loss="gamma" | Log link, adaptive Newton/PCG |
| Tweedie | loss="tweedie" | Log link, power in [1,2] |

Poisson/Tweedie (power below 2) allow nonnegative real targets; Gamma
requires strictly positive targets. Multi-output regression is currently
limited to squared loss. Quantile levels must lie strictly between zero
and one. Optional cumulative-maximum postprocessing enforces ordered
multi-quantile predictions, not a jointly constrained training solution.

Binary needs at least two observations per class in the optimized path.
Multiclass uses class labels; multilabel uses dense 0/1 matrices, including
constant label columns. Nonuniform weights are supported by the shared
reference compiler for all rows/tasks, not the optimized scalar routes.

All paths need at least 20 effective training rows. Input adaptation
supports numeric missingness and scalar categories. More than 64 adapted
features selects a bounded supervised screening/projection path across all
11 tasks. Scalar and multi-output squared regression support conditional
signed-residual marginal distributions and prediction intervals after
independent held-out calibration (at least 40 rows by default).
Multi-output intervals support both per-output and simultaneous coverage.
Reference weighting and known-density-ratio conformal calibration are
supported; multi-quantile heads cannot be residual-calibrated. See [limitations](limitations.md) for unsupported features
and [migration notes](api_reference.md#migration-from-older-engines) for removed APIs.


All regression losses accept a known additive offset on their link
scale; Poisson additionally accepts positive exposure. The fitted
baseline is returned when prediction metadata is omitted. Sample weights
and residual calibration are compatible with these terms.


Every current structured point-prediction route and fitted residual
distribution supports versioned portable inference. The restored model
cannot train or calibrate. Primitive scalar categories and labels are
supported; see the portable format limits in [API reference](api_reference.md).
