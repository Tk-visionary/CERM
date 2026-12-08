"""Public structured estimator contracts and native/reference numerical checks."""
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils import get_tags

from cerm import CERMAdaptiveClassifier, CERMStructuredRegressor


def data(n=240, d=5):
    rng = np.random.default_rng(19711)
    X = rng.random((n, d))
    y = np.sin(7 * X[:, 0]) + .6 * X[:, min(1, d - 1)]
    return X, y


@pytest.mark.parametrize("strategy", ["fixed", "histogram", "logistic"])
def test_binary_labels_clone_and_persistence(strategy):
    X, y = data()
    labels = np.where(y > .3, "high", "low")
    m = CERMAdaptiveClassifier(strategy=strategy, random_state=19711)
    assert clone(m).get_params() == m.get_params()
    assert get_tags(m).classifier_tags.multi_class
    with pytest.raises(NotFittedError):
        m.predict(X)
    m.fit(X, labels)
    assert m.fit_diagnostics_["loss"] == "binary_logistic"
    assert m.fit_diagnostics_["coefficient_solver"] == "adaptive_newton"
    p = m.predict_proba(X[:40])
    assert p.shape == (40, 2)
    np.testing.assert_allclose(p.sum(axis=1), 1.)
    assert (p > 0).all()
    np.testing.assert_array_equal(m.predict(X[:40]), m.classes_[p.argmax(1)])
    np.testing.assert_allclose(m.decision_function(X[:40]), np.log(p[:, 1] / p[:, 0]))
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict_proba(X[:40]), p)
    np.testing.assert_allclose(m.predict_proba(X[:1]), p[:1], atol=1e-12)


@pytest.mark.parametrize("n", [120, 1100])
def test_regression_fit_prediction_and_copy(n):
    X, y = data(n)
    m = CERMStructuredRegressor(random_state=19711)
    assert clone(m).get_params() == m.get_params()
    with pytest.raises(NotFittedError):
        m.predict(X)
    V = X[:20].copy()
    m.fit(X, y)
    assert m.fit_diagnostics_["loss"] == "squared"
    assert m.fit_diagnostics_["coefficient_solver"] == "quadratic_moments"
    p = m.predict(V)
    assert np.isfinite(p).all()
    assert p.shape == (20,)
    np.testing.assert_allclose(m.predict(V[:1]), p[:1], atol=1e-12)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict(V), p)
    X[:] = 0
    y[:] = 0
    np.testing.assert_array_equal(m.predict(V), p)


def test_numeric_schema_and_degenerate_targets():
    X, y = data(64, 1)
    f = pd.DataFrame(X, columns=["a"])
    m = CERMStructuredRegressor().fit(f, np.full(len(X), 2.5))
    np.testing.assert_array_equal(m.predict(f), np.full(len(X), 2.5))
    with pytest.raises(ValueError):
        m.predict(pd.DataFrame(X, columns=["b"]))
    m = CERMAdaptiveClassifier().fit(f, y > .3)
    assert m.predict_proba(f).shape == (len(X), 2)
    for labels in (np.zeros(len(X)), np.c_[np.arange(len(X)) % 3, np.zeros(len(X))], y):
        with pytest.raises(ValueError):
            CERMAdaptiveClassifier().fit(X, labels)
    with pytest.raises(ValueError):
        CERMAdaptiveClassifier(strategy="bad").fit(X, y > .3)
    for cls, target in ((CERMStructuredRegressor, y), (CERMAdaptiveClassifier, y > .3)):
        with pytest.raises(ValueError):
            cls(random_state=-1).fit(X, target)
        with pytest.raises(ValueError):
            cls().fit(X[:10], target[:10])
        with pytest.raises(ValueError):
            cls().fit(np.ones((len(X), 65)), target)
        bad = X.copy()
        bad[0, 0] = np.nan
        with pytest.raises(ValueError):
            cls().fit(bad, target)


@pytest.mark.parametrize("strategy", ["fixed", "histogram", "logistic"])
def test_compiler_free_binary(monkeypatch, strategy):
    monkeypatch.setenv("CERM_PERTURBATION_PYTHON", "1")
    X, y = data()
    m = CERMAdaptiveClassifier(strategy=strategy).fit(X, y > .3)
    assert np.isfinite(m.predict_proba(X)).all()


def test_compiler_free_regression(monkeypatch):
    monkeypatch.setenv("CERM_PERTURBATION_PYTHON", "1")
    X, y = data()
    m = CERMStructuredRegressor().fit(X, y)
    assert np.isfinite(m.predict(X)).all()


def test_native_moments_reference(monkeypatch):
    from cerm._internal.structured.nested import raw_mom

    rng = np.random.default_rng(19711)
    A = rng.normal(size=(100, 8))
    r = rng.normal(size=100)
    p = rng.uniform(size=100)
    t = rng.uniform(size=100)
    a = raw_mom(A, r, p, t, 17)
    monkeypatch.setenv("CERM_PERTURBATION_PYTHON", "1")
    b = raw_mom(A, r, p, t, 17)
    for u, v in zip(a, b):
        np.testing.assert_allclose(u, v, rtol=1e-10, atol=1e-10)
