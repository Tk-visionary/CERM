"""Original-objective oracles and guarded tensor enrichment for migrated heads."""
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import softmax, expit
from threadpoolctl import threadpool_limits

from cerm import CERMClassifier, CERMRegressor, load_portable
from cerm._internal.structured.losses import HuberLoss, SoftmaxLoss, IndependentLogisticLoss
from cerm._internal.structured.weights import WeightedLoss
from cerm._internal.structured.preconditioned_head import fit_preconditioned
from cerm._internal.structured.generalized_head import fit_head
from cerm._internal.structured.guarded_basis import conditional_order


@pytest.mark.parametrize("weighted",[False,True])
@pytest.mark.parametrize("kind",["huber","softmax","multilabel"])
def test_preconditioned_head_preserves_full_original_objective(kind,weighted):
    rng=np.random.default_rng(20941)
    X=rng.normal(size=(320,8))
    # Near-duplicate directions and substantially different scales.
    A=np.c_[np.ones(len(X)),X,X[:,0]+1e-7*X[:,1],X[:,2]*.01]
    f=X@rng.normal(size=(8,3))*.4
    if kind=="huber":
        loss=HuberLoss(.7);y=f[:,0]+rng.standard_t(3,len(X))*.5
    elif kind=="softmax":
        loss=SoftmaxLoss();p=softmax(f,axis=1)
        y=np.eye(3)[[rng.choice(3,p=t) for t in p]]
    else:
        loss=IndependentLogisticLoss()
        y=rng.binomial(1,expit(f)).astype(float)
        y[:,-1]=1.  # constant label retains finite penalized optimum
    w=rng.uniform(.2,2.,len(y)) if weighted else None
    obj=loss if w is None else WeightedLoss(loss,w)
    pen=np.full(A.shape[1],.5);pen[0]=1e-6
    pp=pen if y.ndim==1 else pen[:,None]
    with threadpool_limits(limits=1):
        b,diag=fit_preconditioned(loss,A,y,pen,w)
        assert diag["converged"]
        def fun(x):
            v=x.reshape(b.shape);f=A@v
            return obj.value(y,f)+.5*float(np.sum(pp*v*v)),(-A.T@obj.negative_gradient(y,f)+pp*v).ravel()
        reference=minimize(fun,np.zeros(b.size),jac=True,method="BFGS",options={"gtol":1e-8,"maxiter":2000})
        value,grad=fun(b.ravel())
        np.testing.assert_allclose(value,reference.fun,atol=1e-7,rtol=1e-9)
        assert np.max(np.abs(grad))<1e-4


def test_conditional_basis_order_matches_dense_schur_oracle():
    rng=np.random.default_rng(20942)
    n,p,q,k=170,7,25,3
    A=np.c_[np.ones(n),rng.normal(size=(n,p-1))]
    Z=rng.normal(size=(n,q));Z[:,0]=A[:,1]+.01*Z[:,0]
    r=rng.normal(size=(n,k));h=rng.uniform(.05,1.,n)
    pen=np.full(p,.5);pen[0]=1e-6
    g=A.T@r-rng.normal(size=(p,k))*.5
    want=[]
    for _ in range(6):
        D=np.column_stack([A,Z[:,want]])
        d=np.r_[pen,np.full(len(want),.5)]
        G=D.T@(h[:,None]*D)+np.diag(d)
        grad=np.vstack([g,Z[:,want].T@r])
        gains=[]
        for j in range(q):
            if j in want:continue
            z=Z[:,j];cross=D.T@(h*z)
            S=z@(h*z)+.5-cross@np.linalg.solve(G,cross)
            t=z@r-cross@np.linalg.solve(G,grad)
            gains.append((float(t@t/S),j))
        want.append(max(gains)[1])
    assert conditional_order(A,Z,r,h,pen,g,6)==want


def test_reference_head_switch_and_portable(monkeypatch,tmp_path):
    # Isolate this Stage209-specific switch test from the Stage210 CI opt-in.
    monkeypatch.setenv("CERM_MULTICLASS_210","off")
    rng=np.random.default_rng(20943)
    X=rng.normal(size=(500,6));y=np.digitize(X[:,0]+.5*X[:,1]+rng.normal(size=len(X))*.4,[-.5,.5])
    w=rng.uniform(.2,1.8,len(y))
    monkeypatch.setenv("CERM_HEAD_209","0")
    a=CERMClassifier(random_state=20943).fit(X,y,sample_weight=w)
    monkeypatch.setenv("CERM_HEAD_209","1")
    b=CERMClassifier(random_state=20943).fit(X,y,sample_weight=w)
    assert b.fit_diagnostics_["solver"]=="whitened_lbfgs"
    assert a._engine_.basis.grammar.active==b._engine_.basis.grammar.active
    np.testing.assert_allclose(a.predict_proba(X),b.predict_proba(X),atol=1e-5,rtol=1e-5)
    p=b.predict_proba(X)
    np.testing.assert_array_equal(p,load_portable(b.export(tmp_path/"m.cerm")).predict_proba(X))
    # Tiny systems retain the existing route.
    A=np.c_[np.ones(40),X[:40]]
    _,d=fit_head(SoftmaxLoss(),A,np.eye(3)[y[:40]],np.full(A.shape[1],.5))
    assert d["solver"]=="lbfgs"


def test_guarded_enrichment_accepts_structured_signal_and_preserves_portable(monkeypatch,tmp_path):
    # Isolate the Stage209-specific structure test from Stage211 CI.
    monkeypatch.setenv("CERM_MULTIOUTPUT_211","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_212","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_213","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_214","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_215","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_216","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_217","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_218","off")
    rng=np.random.default_rng(20944)
    X=rng.uniform(-1,1,(1200,5))
    y=np.c_[np.sin(6*X[:,0])*np.cos(5*X[:,1]),np.sin(4*X[:,0])*X[:,1]]*4
    y+=rng.normal(size=y.shape)*.05
    monkeypatch.setenv("CERM_HEAD_209","1")
    monkeypatch.setenv("CERM_BASIS_209","off")
    old=CERMRegressor(random_state=20944).fit(X[:900],y[:900])
    monkeypatch.setenv("CERM_BASIS_209","guarded")
    m=CERMRegressor(random_state=20944).fit(X[:900],y[:900])
    d=m.fit_diagnostics_
    assert d["enrichment"]=="accepted"
    assert d["validation_gain"]>d["validation_guard"]
    assert any(r[0]=="tensor" for r in m._engine_.basis.grammar.active)
    p=m.predict(X[900:])
    assert np.mean((p-y[900:])**2)<np.mean((old.predict(X[900:])-y[900:])**2)
    np.testing.assert_array_equal(p,load_portable(m.export(tmp_path/"m.cerm")).predict(X[900:]))
    # Weight-aware solver is allowed, but the experimental enrichment
    # does not change weighted structure selection.
    w=np.linspace(.2,1.8,900)
    m=CERMRegressor(random_state=20944).fit(X[:900],y[:900],sample_weight=w)
    assert "enrichment" not in m.fit_diagnostics_


def test_guard_rejects_when_heldout_gain_is_insufficient(monkeypatch):
    from cerm._internal.structured import guarded_basis
    rng=np.random.default_rng(20945);X=rng.normal(size=(320,4));y=X[:,:2]
    # A duplicate constant candidate cannot create an actual validation
    # improvement of the stipulated size; no candidate-selection leakage.
    monkeypatch.setattr(guarded_basis,"enrich",lambda *a,**k:[("one",)])
    from cerm._internal.structured.losses import MultiSquaredLoss
    basis,diag=guarded_basis.guarded_enrichment(X,y,MultiSquaredLoss(),20945)
    assert basis is None and diag["enrichment"]=="rejected"
