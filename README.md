# CERM

Structured adaptive function models for tabular learning.

CERM learns a shared representation of input features and optimizes its
coefficients for a task-specific loss. Its scalar squared regression and
binary classification paths use adaptive function growth, nested sufficient
statistics and specialized numerical solvers. Additional tasks currently
use a simpler shared-basis reference implementation.

CERM is research software (alpha). It is not a universal improvement over
gradient-boosted trees; see the [benchmark evidence](docs/benchmarking.md)
and [limitations](docs/limitations.md).

## Install

```bash
pip install git+https://github.com/Tk-visionary/CERM.git
```

The examples below describe the development branch, not necessarily the
last published PyPI release. See [installation](docs/installation.md).

## Quick start

```python
from cerm import CERMRegressor, CERMClassifier
import joblib

model = CERMClassifier(random_state=42).fit(X_train, y_train)
probability = model.predict_proba(X_test)
prediction = model.predict(X_test)
joblib.dump(model, "cerm_model.joblib")

regressor = CERMRegressor(random_state=42).fit(X_reg, y_reg)
regression_prediction = regressor.predict(X_reg_test)
```

Use `CERMRegressor(loss="poisson")`, `loss="huber"`,
`loss="quantile"`, `loss="multi_quantile"`, `loss="gamma"` or
`loss="tweedie"` for other regression objectives. Classifiers accept
binary labels, multiclass labels or multilabel indicator matrices.
Multiple continuous target columns select multi-output squared regression.
Both estimators accept `sample_weight`; the nonuniform-weight path uses
the reference solver. Numeric missing entries and scalar categorical
features are adapted using training data only. Wide tables use bounded
supervised feature screening and optional residual projections. Scalar and multi-output
regressors support conditional residual marginal distributions and conformal
prediction intervals (including simultaneous regions and weighted calibration)
after independent held-out calibration.

Known offsets are supported by all regression losses, and positive exposure
by Poisson regression. Supply new known terms at prediction/calibration time.

For deployment, export an inference-only file and restore it without
pickle or the training engine:

```python
from cerm import CERMClassifier, load_portable

model = CERMClassifier().fit(X_train, y_train)
model.export("model.cerm")
predictor = load_portable("model.cerm")
prediction = predictor.predict(X_test)
```

The versioned portable file supports every current structured task,
including calibrated residual distributions. See the
[API reference](docs/api_reference.md) for inference-only deployment,
metadata and limitations. Do not share donor-based models without
checking training-data privacy.

## Documentation

- [Getting started](docs/getting_started.md)
- [API and parameters](docs/api_reference.md)
- [Task support](docs/tasks.md)
- [Architecture and algorithms](docs/architecture.md)
- [Benchmark evidence](docs/benchmarking.md)
- [Limitations](docs/limitations.md)
- [Development and CI](docs/development.md)
- [Migration from historical engines](docs/legacy.md)

## Compatibility

The two default estimator names now use the structured engine.
Existing finite-state/fused-specific constructors and deployment programs
remain accessible through `cerm.legacy` during migration. The old advanced
keyword parameters are not interpreted as new-model options. See the
[migration guide](docs/legacy.md) before upgrading an existing model.

License: Apache-2.0. See [LICENSE](LICENSE),
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and
[PROVENANCE.md](PROVENANCE.md). Cite this repository using [CITATION.cff](CITATION.cff).
