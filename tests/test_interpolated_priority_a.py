"""Regression tests for experimental Krylov, screening and implicit training."""
import numpy as np
import pytest
from scipy import sparse, linalg
from sklearn.linear_model import Ridge

from cerm._internal.cerm_interpolated_krylov import (
    shared_shifted_krylov, shared_inverse_shifted_path, dual_rmse_interval,
    validation_row_rms,
)
from cerm._internal.cerm_interpolated_regression import (
    InterpolatedStateDesign, InterpolatedStateRegressor, _kernel_orders,
    _center_train_kernel, _center_cross_kernel, _ALPHAS, _ridge_path,
)
from cerm._internal.cerm_interpolated_operator import (
    TensorTableOperator, native_kernel_orders, matrix_free_ridge_path,
)
from cerm._internal.cerm_interpolated_gate import AdaptiveInterpolatedRegressor


@pytest.mark.parametrize("inverse",[False,True])
def test_shared_shifted_solver_and_actual_residual(inverse):
    rng = np.random.default_rng(18)
    A = rng.normal(size=(70,16))
    gram = A@A.T
    rhs = rng.normal(size=len(A))
    if inverse:
        solutions,residuals,steps = shared_inverse_shifted_path(gram,rhs,_ALPHAS,70)
    else:
        solutions,residuals,steps = shared_shifted_krylov(lambda x:gram@x,rhs,_ALPHAS,70)
    assert 0<steps<=70
    for alpha,solution,residual in zip(_ALPHAS,solutions,residuals):
        direct = linalg.solve(gram+alpha*np.eye(len(A)),rhs,assume_a="pos")
        np.testing.assert_allclose(solution,direct,rtol=1e-7,atol=1e-6)
        np.testing.assert_allclose(residual,np.linalg.norm(gram@solution+alpha*solution-rhs),
                                   atol=2e-10,rtol=0)


def test_validation_intervals_contain_exact_ridge_for_incomplete_solves():
    rng = np.random.default_rng(24)
    A = rng.normal(size=(83,21))
    B = rng.normal(size=(27,21))
    y = rng.normal(size=len(A))+10
    yv = rng.normal(size=len(B))+10
    K,cross = A@A.T,B@A.T
    gram,mean = _center_train_kernel(K)
    centered_cross = _center_cross_kernel(cross,mean)
    row_rms = validation_row_rms(np.sum(B*B,axis=1),cross,K)
    solutions,_,_ = shared_shifted_krylov(lambda x:gram@x,y-y.mean(),_ALPHAS,7)
    for alpha,solution in zip(_ALPHAS,solutions):
        low,high,_ = dual_rmse_interval(gram,centered_cross,y-y.mean(),
                                      solution,alpha,yv,y.mean(),row_rms)
        model = Ridge(alpha=alpha).fit(A,y)
        exact = np.sqrt(np.mean((model.predict(B)-yv)**2))
        assert low<=exact<=high


@pytest.mark.parametrize("solver",["krylov","inverse_krylov"])
def test_screening_keeps_reference_winner(solver):
    rng = np.random.default_rng(52)
    X = rng.uniform(-1,1,(300,4))
    y = X[:,0]*X[:,1]+X[:,2]**2+.1*rng.normal(size=len(X))
    full = InterpolatedStateRegressor(random_state=17).fit(X,y)
    model = InterpolatedStateRegressor(random_state=17,solver=solver).fit(X,y)
    assert model.selection_[2:]==full.selection_[2:]
    np.testing.assert_allclose(model.predict(X),full.predict(X),atol=1e-9,rtol=0)
    stats = model.screening_diagnostics_
    assert stats["intervals"]>0
    assert stats["screened"]+model.selection_evaluations_==model.full_search_evaluations_


def test_screening_ties_fail_open():
    X = np.zeros((90,3))
    y = np.ones(len(X))*5.
    full = InterpolatedStateRegressor().fit(X,y)
    screened = InterpolatedStateRegressor(solver="inverse_krylov").fit(X,y)
    assert screened.selection_[2:]==full.selection_[2:]
    np.testing.assert_array_equal(screened.predict(X),full.predict(X))


def test_native_kernel_and_local_operator_match_explicit():
    rng = np.random.default_rng(71)
    X = rng.uniform(-1,1,(77,4))
    X[:,1]=.5
    V = rng.uniform(-2,2,(31,4))
    design = InterpolatedStateDesign(9,3,3).fit(X)
    a,b = design.feature_parts(X),design.feature_parts(V)
    A = design.transform(X)
    native = native_kernel_orders(a,b,3,threads=3)
    if native is None:
        pytest.skip("native interpolated extension unavailable")
    np.testing.assert_allclose(native,np.stack(list(_kernel_orders(a,b,3))),atol=2e-14,rtol=0)
    symmetric = native_kernel_orders(a,a,3,threads=3)
    np.testing.assert_allclose(symmetric,np.stack(list(_kernel_orders(a,a,3))),atol=2e-14,rtol=0)
    for enabled in (False,True):
        op = TensorTableOperator(a,3,native=enabled,chunk_rows=13)
        w,z = rng.normal(size=A.shape[1]),rng.normal(size=len(X))
        np.testing.assert_allclose(op@w,A@w,atol=2e-13,rtol=0)
        np.testing.assert_allclose(op.rmatvec(z),A.T@z,atol=2e-13,rtol=0)
        np.testing.assert_allclose(op.normal_matvec(w),A.T@(A@w),atol=2e-12,rtol=0)
        np.testing.assert_allclose(op.gram_diagonal(),
                                   np.asarray(A.multiply(A).sum(axis=0)).ravel(),atol=2e-13,rtol=0)


def test_matrix_free_ridge_prediction_and_normal_residual():
    rng = np.random.default_rng(21)
    X = rng.normal(size=(170,3))
    y = X[:,0]*X[:,1]+.1*rng.normal(size=len(X))
    design = InterpolatedStateDesign(5,3,3).fit(X)
    A = design.transform(X)
    op = TensorTableOperator(design.feature_parts(X),3,native=True)
    for alpha,(coef,intercept,info) in zip((.01,.1,1.),matrix_free_ridge_path(op,y,(.01,.1,1.),16)):
        ref,ref_b = next(_ridge_path(A,y,(alpha,)))
        np.testing.assert_allclose(op@coef+intercept,A@ref+ref_b,atol=2e-6,rtol=0)
        assert info["normal_residual"]<1e-4


def test_large_selection_uses_matrix_free_path(monkeypatch):
    from cerm._internal import cerm_interpolated_regression as module
    rng = np.random.default_rng(81)
    X = rng.normal(size=(110,2))
    y = 3*X[:,0]*X[:,1]+.1*rng.normal(size=len(X))
    full = InterpolatedStateRegressor(max_order=2).fit(X,y)
    monkeypatch.setattr(module,"_DENSE_SYSTEM_LIMIT",20)
    model = InterpolatedStateRegressor(max_order=2,large_solver="matrix_free",
                                      kernel_backend="native",krylov_steps=24).fit(X,y)
    assert model.selection_solver_counts_["matrix_free"]>0
    assert model.matrix_free_diagnostics_
    assert model.selection_[2:]==full.selection_[2:]
    np.testing.assert_allclose(model.predict(X),full.predict(X),atol=2e-5,rtol=0)


def test_gate_training_partition_isolation_and_refit(monkeypatch):
    from sklearn.model_selection import train_test_split
    n = 160
    X = np.arange(n,dtype=float)[:,None]
    y = X[:,0].copy()
    calls = []
    class Fake:
        def __init__(self,kind): self.kind=kind
        def fit(self,X,y):
            calls.append((self.kind,set(X[:,0].astype(int))))
            return self
        def predict(self,X):
            return X[:,0]+(20 if self.kind=="ordinary" else 0.)
    monkeypatch.setattr(AdaptiveInterpolatedRegressor,"_baseline",lambda self:Fake("ordinary"))
    monkeypatch.setattr(AdaptiveInterpolatedRegressor,"_interpolated",lambda self:Fake("interpolated"))
    gate = AdaptiveInterpolatedRegressor(random_state=17).fit(X,y)
    train,valid = train_test_split(np.arange(n),test_size=.25,random_state=718)
    assert calls[:2]==[("ordinary",set(train)),("interpolated",set(train))]
    assert calls[-1]==("interpolated",set(range(n)))
    assert not calls[0][1].intersection(valid)
    assert gate.selected_kind_=="interpolated"
    np.testing.assert_array_equal(gate.predict(X),y)


def test_gate_skips_constant_and_small_inputs():
    X = np.arange(40,dtype=float)[:,None]
    gate = AdaptiveInterpolatedRegressor().fit(X,np.full(len(X),4.))
    assert gate.selected_kind_=="ordinary"
    np.testing.assert_allclose(gate.predict(X),4.,atol=1e-8,rtol=0)


def test_native_kernel_unavailable_falls_back(monkeypatch):
    from cerm._internal import cerm_interpolated_regression as module
    rng = np.random.default_rng(4)
    X = rng.normal(size=(90,3))
    y = X[:,0]*X[:,1]+.2*rng.normal(size=len(X))
    reference = InterpolatedStateRegressor().fit(X,y)
    monkeypatch.setattr(module,"native_kernel_orders",lambda *a,**k:None)
    model = InterpolatedStateRegressor(kernel_backend="native").fit(X,y)
    assert model.kernel_backend_counts_["native"]==0
    assert model.kernel_backend_counts_["numpy"]>0
    assert model.selection_[2:]==reference.selection_[2:]
    np.testing.assert_allclose(model.predict(X),reference.predict(X),atol=1e-12,rtol=0)


def test_gate_rejects_unhelpful_interpolation(monkeypatch):
    X = np.arange(120,dtype=float)[:,None]
    y = X[:,0]
    class Fake:
        def __init__(self,kind): self.kind=kind
        def fit(self,X,y): return self
        def predict(self,X): return X[:,0]+(1. if self.kind=="interpolated" else 0.)
    monkeypatch.setattr(AdaptiveInterpolatedRegressor,"_baseline",lambda self:Fake("ordinary"))
    monkeypatch.setattr(AdaptiveInterpolatedRegressor,"_interpolated",lambda self:Fake("interpolated"))
    model = AdaptiveInterpolatedRegressor().fit(X,y)
    assert model.selected_kind_=="ordinary"
    assert model.gate_diagnostics_["reason"]=="margin_not_passed"
    np.testing.assert_array_equal(model.predict(X),y)
