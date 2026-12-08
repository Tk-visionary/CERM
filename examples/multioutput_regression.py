import numpy as np
from cerm import CERMRegressor

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 6))
y = np.column_stack((X[:, 0] + X[:, 1], X[:, 0] - X[:, 2]))
model = CERMRegressor().fit(X, y)
print(model.predict(X[:5]))
