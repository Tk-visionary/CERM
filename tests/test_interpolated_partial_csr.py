"""Proposal cache, single-Gram solves and independent certification."""
import numpy as np
import pytest
from scipy import sparse, linalg

from cerm._internal.cerm_interpolated_cache import PartialCSRProposal, make_partial_csr
from cerm._internal.cerm_interpolated_operator import TensorTableOperator
from cerm._internal.cerm_interpolated_regression import (
    InterpolatedStateDesign, _owned_centered_gram, _owned_primal_path, _ridge_path,
)
from cerm._internal.cerm_interpolated_certificate import CertifiedRidgeBounds
from cerm._internal.cerm_interpolated_adaptive import DirectionalRidgeBounds


@pytest.mark.parametrize("order",[1,2,3])
@pytest.mark.parametrize("budget",[0,1024,4096,1024**2])
def test_partial_csr_budget_and_products(order,budget):
    rng = np.random.default_rng(72)
    X = rng.uniform(-1,1,(61,4))
    d = InterpolatedStateDesign(5,3,order).fit(X)
    op = TensorTableOperator(d.feature_parts(X),order)
    A = d.transform(X)
    cache = PartialCSRProposal(op,budget,chunk_bytes=512)
    assert cache.cache_bytes<=budget
    if op.core is not None and budget>=4096:
        assert cache.cached_rows>0
    if cache.cache is not None:
        assert cache.cache.shape==(cache.cached_rows,op.shape[1])
        if cache.tail is not None:
            assert np.shares_memory(cache.tail.indices,op.packed.indices)
            assert np.shares_memory(cache.tail.values,op.packed.values)
    x = rng.normal(size=A.shape[1])
    z = rng.normal(size=A.shape[0])
    np.testing.assert_allclose(cache.matvec(x),A@x,atol=2e-12,rtol=0)
    np.testing.assert_allclose(cache.rmatvec(z),A.T@z,atol=2e-12,rtol=0)
    np.testing.assert_allclose(cache.normal_matvec(x),A.T@(A@x),atol=2e-11,rtol=0)


def test_cache_failure_and_no_native_fallback(monkeypatch):
    import cerm._internal.cerm_interpolated_cache as module

    op = TensorTableOperator([sparse.eye(8,format="csr")],1,native=False)
    cache = make_partial_csr(op,1024)
    assert cache.cache is None and cache.cached_rows==0
    original = module.PartialCSRProposal
    def unavailable(operator,budget):
        if budget:
            raise MemoryError("simulated allocation failure")
        return original(operator,budget)
    monkeypatch.setattr(module,"PartialCSRProposal",unavailable)
    result = make_partial_csr(op,4096)
    np.testing.assert_array_equal(result.matvec(np.ones(8)),np.ones(8))


def test_cache_does_not_change_independent_certificate():
    rng = np.random.default_rng(52)
    X = rng.uniform(-1,1,(40,3))
    y = rng.normal(size=len(X))
    d = InterpolatedStateDesign(5,1,2).fit(X[:30])
    left,right = d.feature_parts(X[:30]),d.feature_parts(X[30:])
    A,B = TensorTableOperator(left,2),TensorTableOperator(right,2)
    if A.core is None or not A.core.interpolated_binary64_ok():
        pytest.skip("native verifier unavailable")
    cert = CertifiedRidgeBounds(left,right,2,y[:30],y[30:],train_operator=A,valid_operator=B)
    bounds = DirectionalRidgeBounds(cert)
    x = rng.normal(size=A.shape[0])
    before = bounds.evaluate(x,.1,True)
    cache = make_partial_csr(A,4096)
    assert cache.cache is not None
    cache.cache.data *= 1.01  # Simulate an inaccurate proposal operator.
    assert bounds.evaluate(x,.1,True)==before
    assert cert.train.operator is A


@pytest.mark.parametrize("alphas",[(.01,),(.001,.01,.1,1.)])
def test_owned_gram_path_matches_direct_and_checks_residual(alphas):
    rng = np.random.default_rng(114)
    A = sparse.random(550,400,density=.06,format="csr",random_state=rng)
    y = rng.normal(size=A.shape[0])
    mu = np.asarray(A.mean(axis=0)).ravel()
    gram = _owned_centered_gram(A,mu,block_bytes=128*1024)
    assert gram.flags.f_contiguous and gram.flags.owndata
    np.testing.assert_allclose(gram,(A.T@A).toarray()-len(y)*np.outer(mu,mu),
                               atol=1e-12,rtol=0)
    result = _owned_primal_path(A,y-y.mean(),mu,alphas)
    ref = list(_ridge_path(A,y,alphas,cholesky_only=True))
    for w,(expected,_) in zip(result,ref):
        np.testing.assert_allclose(w,expected,atol=2e-8,rtol=0)


def test_owned_gram_failure_repeats_original_path(monkeypatch):
    from cerm._internal import cerm_interpolated_regression as module

    rng = np.random.default_rng(15)
    A = sparse.random(520,400,density=.03,format="csr",random_state=rng)
    y = rng.normal(size=A.shape[0])
    ref = list(_ridge_path(A,y,(.1,1.),cholesky_only=True))
    def failed(*args):
        raise linalg.LinAlgError("simulated reduction failure")
    monkeypatch.setattr(module,"_owned_primal_path",failed)
    actual = list(_ridge_path(A,y,(.1,1.),owned_gram=True,cholesky_only=True))
    for (w,b),(expected,offset) in zip(actual,ref):
        np.testing.assert_array_equal(w,expected)
        assert b==offset
