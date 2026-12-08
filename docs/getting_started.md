# Getting started

Use the ordinary scikit-learn fit/predict interface:

```python
import numpy as np
import joblib
from cerm import CERMRegressor, CERMClassifier

model = CERMClassifier(random_state=42).fit(X_train, y_train)
probability = model.predict_proba(X_test)
labels = model.predict(X_test)
joblib.dump(model, "cerm_model.joblib")

regressor = CERMRegressor(random_state=42).fit(X_reg, y_reg)
prediction = regressor.predict(X_reg_test)
```

Other losses and output types use the same entry points:

```python
robust = CERMRegressor(loss="huber").fit(X_reg, y_reg)
quantiles = CERMRegressor(
    loss="multi_quantile", quantiles=(0.1, 0.5, 0.9)
).fit(X_reg, y_reg)
count = CERMRegressor(loss="poisson").fit(X_reg, np.abs(y_reg))

multiclass = CERMClassifier().fit(X, np.digitize(X[:, 0], [-0.5, 0.5]))
multilabel = CERMClassifier().fit(X, np.column_stack([X[:, 0] > 0, X[:, 1] > 0]))
multioutput = CERMRegressor().fit(X, np.column_stack([y_reg, X[:, 0]]))
```

Use pandas DataFrames for mixed numeric and scalar categorical features.
Missing numeric values are imputed from training medians; unseen
categories use a designated other state. A training-time adapter is saved
with the fitted model. Both estimators accept nonnegative sample weights.

Use sklearn pipelines or GridSearchCV for preprocessing and hyperparameter
selection. The default regression and classification use the newer
structured paths; older finite-state tuning or export options are only
in [cerm.legacy](legacy.md). Model files may contain training data,
particularly the regression residual correction. Load only trusted files.


For conditional residual quantiles and prediction intervals, fit a scalar
or multi-output squared regression model on proper training data, then calibrate on a separate
held-out sample. Keep the final test data separate from both. Call
`model.calibrate_distribution(X_cal, y_cal)` followed by
`model.predict_interval(X_test, coverage=0.9)`. The default calibration
requires at least 40 held-out rows and uses split conformal marginal coverage
under exchangeability. See [API reference](api_reference.md).


For multi-output predictions, use simultaneous=True in predict_interval
to calibrate the event that every output lies in its interval.
Reference-only calibration weights are supplied via sample_weight in
calibrate_distribution. For known covariate-shift density ratios, use
weight_mode="importance" and pass the corresponding test_weight on
predict_interval. Do not apply the covariate-shift guarantee to arbitrary
or estimated weights. See [API reference](api_reference.md).


For count regression with known observation time or other positive exposure:

```python
import numpy as np
from cerm import CERMRegressor

rng = np.random.default_rng(203)
X_train = rng.normal(size=(100, 4))
X_test = rng.normal(size=(20, 4))
exposure_train = rng.uniform(0.5, 3, len(X_train))
exposure_test = rng.uniform(0.5, 3, len(X_test))
offset_train = np.zeros(len(X_train))
offset_test = np.zeros(len(X_test))
y_train = rng.poisson(exposure_train * np.exp(0.3 * X_train[:, 0]))
counts = CERMRegressor(loss="poisson")
counts.fit(X_train, y_train, offset=offset_train, exposure=exposure_train)
rate = counts.predict(X_test)
expected_counts = counts.predict(
    X_test, offset=offset_test, exposure=exposure_test
)
```

Offset is optional and is additive on the link scale. Supply metadata
on the calibration and prediction batches too if using calibrated
prediction intervals for totals. Other regression losses accept offset;
exposure is reserved for Poisson.


Export the fitted point model or calibrated distribution for inference:

```python
import numpy as np
from cerm import CERMRegressor, load_portable

rng = np.random.default_rng(204)
X = rng.normal(size=(150, 3))
y = X[:, 0] + 0.2 * rng.normal(size=len(X))
portable_regressor = CERMRegressor().fit(X[:90], y[:90])
portable_regressor.calibrate_distribution(X[90:140], y[90:140])
portable_regressor.export("model.cerm")
predictor = load_portable("model.cerm")
bounds = predictor.predict_interval(X[140:], coverage=0.9)
```

The restored model is inference-only; retain the training estimator for
future fitting or calibration. See [API reference](api_reference.md) for
the inference-only runtime archive and security/privacy boundaries.
