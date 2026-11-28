# Validation errors

CERM uses a small public exception taxonomy for errors that users can reasonably
recover from in ordinary Python workflows. The classes remain subclasses of the
historical built-in exceptions, so existing `except ValueError` and
`except RuntimeError` handlers continue to work.

```python
from cerm import (
    CERMDataSchemaError,
    CERMParameterError,
    CERMAliasConflictError,
    CERMResourceLimitError,
)
```

## DataFrame schema mismatch

A model fitted with a DataFrame remembers its input columns. Prediction accepts
the same columns in a different order, but missing or unexpected columns raise
`CERMDataSchemaError` with both lists and a recovery hint.

## Categorical specification

Invalid categorical/embedding public parameter values use the public parameter
validation path. String-vs-sequence type mistakes remain `TypeError`; invalid
value combinations are validation errors. A column cannot simultaneously be
configured as categorical and embedding.

## Semantic versus historical parameters

CERM keeps historical constructor names for scikit-learn cloning and
reproducibility. For predictive HPO, prefer direct parameters as described in
[Parameters](parameters.md). Convenience aliases such as `state_detail` and
`feature_budget` remain available. Conflicting non-default direct values are
rejected when validating the configuration, rather than silently mixing them.
For example, `state_detail="coarse"` requests four bins, while an explicit
non-default `max_bins=8` requests eight:

```python
from cerm import CERMClassifier, get_tunable_params

# docs-test: raises CERMParameterError
conflicting = CERMClassifier(state_detail="coarse", max_bins=8)
get_tunable_params(conflicting)  # raises CERMParameterError
```

The historical default `max_bins=16` is treated as an unspecified direct
value by alias resolution, so combining it with `state_detail="coarse"`
resolves to four bins, not an error. Estimator fit may raise a plain
`ValueError` for a deferred conflict; the public parameter helpers raise
`CERMParameterError`. Catch `ValueError` when supporting both paths. The
low-level alias resolver defines `CERMAliasConflictError` as a subtype of
`CERMParameterError`. Prefer one naming style.

## Resource budgets

`CERMResourceLimitError` is raised before an expensive fit when
`resource_policy="raise"` and an explicit structural budget would be exceeded.
The message identifies every violated budget and points to:

```python
plan = model.estimate_fit_resources(X)
print(plan.to_dict())
```

`resource_policy="warn"` emits `CERMResourceWarning` instead. Resource estimates
are structural safety estimates, not measured peak-RSS guarantees.
