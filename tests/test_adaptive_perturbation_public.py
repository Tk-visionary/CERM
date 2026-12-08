"""Public integration and fitted-state regression checks."""
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from cerm import CERMAdaptiveRegressor, CERMFusedRegressor
from cerm.legacy import CERMRegressor
from cerm._internal.perturbation import donor, geometry, model, progressive


def sample(seed=31, n=1500):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 5))
    y = np.sin(8 * X[:, 0]) + X[:, 1] * X[:, 2] + np.where(
        X[:, 3] > .5, X[:, 4], -X[:, 4]
    )
    return X, y


def test_existing_default_and_clone():
    assert issubclass(CERMRegressor, CERMFusedRegressor)
    m = CERMAdaptiveRegressor(local_refinement=True, max_regions=64)
    assert clone(m).get_params() == m.get_params()
    with pytest.raises(NotFittedError):
        m.predict(np.zeros((2, 2)))


@pytest.mark.parametrize("refine", [False, True])
def test_reference_replay_and_persistence(refine, monkeypatch):
    X, y = sample()
    m = CERMAdaptiveRegressor(random_state=31, local_refinement=refine).fit(X[:1200], y[:1200])
    V = X[1200:]
    G = geometry.Geometry(X[:1200], 31)
    if m.local_structure_ is None:
        r, q = model.fit(G, y[:1200], V, m.structure_)
    else:
        r, q = progressive.fit(G, y[:1200], V, m.structure_, m.local_structure_)
    ref = q + donor.predict(G, r, V, 31, m.donor_structure_)
    p = m.predict(V)
    np.testing.assert_allclose(p, ref, atol=1e-9)
    restored = pickle.loads(pickle.dumps(m))
    # Prediction cannot depend on any training path.
    def no_fit(*args, **kwargs):
        raise AssertionError("prediction attempted to refit")
    monkeypatch.setattr(model, "fit", no_fit)
    monkeypatch.setattr(progressive, "fit", no_fit)
    monkeypatch.setattr(donor.Donor, "__init__", no_fit)
    np.testing.assert_array_equal(restored.predict(V), p)
    np.testing.assert_allclose(restored.predict(V[:10]), p[:10], atol=1e-12)
    W = V.copy()
    restored.predict(W)
    W[:] = 0
    np.testing.assert_array_equal(restored.predict(W), restored.predict(W.copy()))


def test_selected_local_field_and_python_fallback(monkeypatch):
    rng = np.random.default_rng(11611)
    n = 12000
    X = rng.random((n, 6))
    a = np.minimum((X[:, 0] * 8).astype(int), 7)
    b = np.minimum((X[:, 1] * 8).astype(int), 7)
    c = rng.normal(0, 1, (8, 8))
    d = rng.normal(0, 1, (8, 8))
    y = (np.sin(6 * X[:, 4]) +
         (1.5 * np.where(X[:, 0] < .5, 1., -1.) +
          1.25 * np.where(X[:, 1] < .5, 1., -1.) + 2 * c[a, b]) *
         (2 * X[:, 2] - 1) +
         1.5 * d[a, b] * ((2 * X[:, 3] - 1)**2 - 1 / 3) +
         .15 * rng.normal(size=n))
    m = CERMAdaptiveRegressor(local_refinement=True, random_state=11611)
    m.fit(X[:9600], y[:9600])
    assert m.local_structure_ is not None
    p = m.predict(X[9600:])
    G = geometry.Geometry(X[:9600], 11611)
    r, q = progressive.fit(G, y[:9600], X[9600:], m.structure_, m.local_structure_)
    q += donor.predict(G, r, X[9600:], 11611, m.donor_structure_)
    np.testing.assert_allclose(p, q, atol=1e-8, rtol=1e-9)
    monkeypatch.setenv("CERM_PERTURBATION_PYTHON", "1")
    other = clone(m).fit(X[:9600], y[:9600])
    assert other.local_structure_ is not None
    np.testing.assert_allclose(p, other.predict(X[9600:]), atol=1e-8, rtol=1e-8)
    np.testing.assert_array_equal(p, pickle.loads(pickle.dumps(m)).predict(X[9600:]))


def test_schema_and_invalid_inputs():
    X, y = sample(n=100)
    frame = pd.DataFrame(X, columns=list("abcde"))
    m = CERMAdaptiveRegressor().fit(frame, y)
    assert tuple(m.feature_names_in_) == tuple(frame.columns)
    assert m.predict(frame).shape == (100,)
    with pytest.raises(ValueError):
        m.predict(frame[list("edcba")])
    with pytest.raises(ValueError):
        m.predict(X[:, :-1])
    with pytest.raises(ValueError):
        m.fit(X[:4], y[:4])
    X[0, 0] = np.nan
    with pytest.raises(ValueError):
        m.fit(X, y)
    with pytest.raises(ValueError):
        CERMAdaptiveRegressor(max_regions=99).fit(frame, y)
    with pytest.raises(ValueError):
        CERMAdaptiveRegressor().fit(frame, np.column_stack((y, y)))
    with pytest.raises(ValueError):
        CERMAdaptiveRegressor().fit(np.zeros((10, 65)), np.arange(10))
    X = np.ones((5, 1))
    y = np.full(5, 3.)
    m = CERMAdaptiveRegressor(local_refinement=True).fit(X, y)
    np.testing.assert_allclose(m.predict(X), y, atol=1e-12)
