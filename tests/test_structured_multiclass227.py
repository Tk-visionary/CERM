"""Stage227 public route, native oracle, guarded fallback and portable validation."""
import copy

import numpy as np
import pytest
from scipy.special import softmax
from sklearn.datasets import make_classification
from threadpoolctl import threadpool_limits

from cerm import CERMClassifier, load_portable
from cerm._internal.structured.fast_multiclass227 import solve
from cerm._internal.structured.native_multiclass227 import posterior
from cerm._portable.codec import write_state
from cerm._portable.exporter import snapshot
from cerm._portable.multiclass_mix import posterior_numpy


def test_multiresolution_native_oracle(monkeypatch):
    rng = np.random.default_rng(227)
    d = rng.random((28, 70)).astype(np.float32)
    d[:, 3:6] = d[:, :3]  # deterministic distance ties
    y = np.arange(70, dtype=np.int32) % 4
    expected = posterior_numpy(d, y, 4)
    np.testing.assert_allclose(posterior(d, y, 4), expected, atol=1e-12)
    monkeypatch.setenv("CERM_PERTURBATION_PYTHON", "1")
    np.testing.assert_array_equal(posterior(d, y, 4), expected)
    np.testing.assert_allclose(expected.sum(axis=2), 1.)


def test_mixed_precision_original_gradient():
    rng = np.random.default_rng(27)
    A = np.c_[np.ones(420), rng.normal(size=(420, 20))]
    Y = np.eye(4)[rng.integers(0, 4, len(A))]
    pen = np.full(A.shape[1], .5)
    pen[0] = 1e-6
    with threadpool_limits(limits=1):
        beta, diag = solve(A, Y, pen)
    grad = A.T @ (softmax(A @ beta, axis=1) - Y) + pen[:, None] * beta
    assert diag["converged"]
    assert np.max(abs(grad)) <= .0033


@pytest.mark.parametrize("python_only", [False, True])
def test_stage227_public_and_portable(monkeypatch, tmp_path, python_only):
    monkeypatch.setenv("CERM_MULTICLASS_227", "1")
    if python_only:
        monkeypatch.setenv("CERM_PERTURBATION_PYTHON", "1")
    X, y = make_classification(n_samples=420, n_features=8, n_informative=5,
                               n_classes=3, random_state=10)
    y = np.array(["a", "b", "c"])[y]
    m = CERMClassifier(random_state=19).fit(X, y)
    assert m.fit_diagnostics_["multiclass_structure"] == "227_mixture"
    assert m.fit_diagnostics_["gradient_inf"] <= .0033
    P = m.predict_proba(X[:43])
    assert np.isfinite(P).all() and np.all(P >= 0)
    np.testing.assert_allclose(P.sum(1), 1.)
    np.testing.assert_allclose(softmax(m.decision_function(X[:43]), axis=1), P)
    path = tmp_path / "model.cerm"
    m.export(path)
    q = load_portable(path)
    np.testing.assert_allclose(q.predict_proba(X[:43]), P, atol=1e-10)
    np.testing.assert_array_equal(q.predict(X[:43]), m.predict(X[:43]))
    np.testing.assert_allclose(q.decision_function(X[:43]), m.decision_function(X[:43]),
                               atol=1e-8)
    state = snapshot(m)
    for key in ("gate", "labels", "scales"):
        bad = copy.deepcopy(state)
        bad["multiclass_mixture"][key].flat[0] = -1
        path = tmp_path / (key + ".cerm")
        write_state(path, bad)
        with pytest.raises(ValueError):
            load_portable(path)


def test_weighted_rare_and_default_routes(monkeypatch):
    X, y = make_classification(n_samples=300, n_features=6, n_informative=4,
                               n_classes=3, random_state=12)
    monkeypatch.setenv("CERM_MULTICLASS_227", "1")
    weighted = CERMClassifier().fit(X, y, sample_weight=np.linspace(.5, 1.5, len(y)))
    assert getattr(weighted._engine_, "mixture", None) is None
    y = np.where(y == 2, 1, y)
    y[0] = 2
    rare = CERMClassifier().fit(X, y)
    assert getattr(rare._engine_, "mixture", None) is None
    monkeypatch.delenv("CERM_MULTICLASS_227")
    default = CERMClassifier().fit(X, np.arange(len(X)) % 3)
    assert getattr(default._engine_, "mixture", None) is None
