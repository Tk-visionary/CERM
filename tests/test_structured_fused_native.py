"""Stage206 fused C++ kernels compared with independent reference paths."""
import os

import numpy as np
import pytest
from scipy.spatial import cKDTree
from sklearn.datasets import load_breast_cancer
from threadpoolctl import threadpool_limits

from cerm import CERMClassifier, CERMRegressor, load_portable
from cerm._internal.structured import (
    cached, fast_initial_stats, fast_neighbors, fused_native, hist_logit, kernels,
)
from cerm._internal.structured.growth import Recipes
from cerm._internal.structured.optimizers import hessian
from cerm._internal.structured.regional import eval_rec, localcoords, matrix
from cerm._internal.structured.signal_fast import recipes, SignalPartition


@pytest.fixture
def cpp(monkeypatch):
    # Forced Python CI still runs the fallback test below.
    if os.environ.get("CERM_PERTURBATION_PYTHON")=="1":
        pytest.skip("native kernels disabled")
    if kernels._load("fused.cpp") is None:
        pytest.skip("C++17 compiler unavailable")
    monkeypatch.setenv("CERM_FUSED_CPP","1")
    return monkeypatch


@pytest.mark.parametrize("d",[8,17,57,64])
def test_fused_primitive_matrix_and_split_moments(cpp,d):
    rng=np.random.default_rng(20601)
    X=rng.normal(size=(173,d));X[:20,0]=0.;X[:,1]=1.
    C=localcoords(Recipes(X).coords(X));r=rng.normal(size=len(X))
    recs=recipes(d)
    candidates=[(j,t) for j in range(d) if j!=1 for t in (.25,.5,.75)]
    A=matrix(C,recs);E=A*r[:,None];Q=A*A
    np.testing.assert_array_equal(fused_native.primitive_matrix(C,recs,eval_rec),A)
    L,V,h,v=fused_native.recipe_split(C,r,recs,candidates)
    expected=fast_initial_stats.splitmom(C[0],E,Q,candidates)
    for a,b in [(L,expected[0]),(V,expected[1]),(h,E.sum(0)),(v,Q.sum(0))]:
        np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)
    cpp.setenv("CERM_FUSED_CPP","0")
    a=SignalPartition(C,r,matrix,depth=2,min_leaf=20,seed=206)
    cpp.setenv("CERM_FUSED_CPP","1")
    b=SignalPartition(C,r,matrix,depth=2,min_leaf=20,seed=206)
    assert a.splits==b.splits and a.children==b.children


def test_fused_weighted_design_and_hessian(cpp):
    rng=np.random.default_rng(20602)
    A=rng.normal(size=(517,71));w=rng.uniform(0.,1.,len(A));w[:3]=0.
    T=fused_native.weighted_design(A,w)
    assert T.flags.f_contiguous
    np.testing.assert_array_equal(T,A*np.sqrt(w)[:,None])
    with threadpool_limits(limits=1):
        expected=A.T@(w[:,None]*A)+np.eye(A.shape[1])*.5
        actual=hessian(A,w,np.full(A.shape[1],.5))
        np.testing.assert_allclose(actual,expected,atol=1e-11,rtol=1e-12)
        cpp.setenv("CERM_FUSED_CPP","0")
        np.testing.assert_array_equal(actual,hessian(A,w,np.full(A.shape[1],.5)))


@pytest.mark.parametrize("d",[3,5,12])
def test_fused_local_bank(cpp,d):
    rng=np.random.default_rng(20603)
    A=rng.normal(size=(300,d));B=rng.normal(size=(91,d));r=rng.normal(size=len(A))
    # Duplicate coordinates exercise distance ties; keep the same neighbor
    # list for both paths.
    A[1]=A[0];B[0]=A[0]
    neighbors=cKDTree(A).query(B,k=64)
    options=dict(ks=(8,16,32,64),linear=True,quad=False,neighbors=neighbors)
    actual=fast_neighbors.predictions(A,B,r,**options)
    cpp.setenv("CERM_FUSED_CPP","0")
    expected=fast_neighbors.predictions(A,B,r,**options)
    assert actual.keys()==expected.keys()
    for k in actual:np.testing.assert_allclose(actual[k],expected[k],rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize("d",[8,33,64])
def test_fused_histograms_and_fold_screen(cpp,d):
    rng=np.random.default_rng(20604)
    U=rng.uniform(0,1,(260,d));U[:,1]=U[:,0]
    U[:3,2]=[0.,1.,.5]
    r=rng.normal(size=len(U));w=rng.uniform(0.,.25,len(U))
    axes=[(0,),(1,),(2,),(3,)]
    for k,aa in [(8,axes),(6,[(0,1),(1,2),(1,3),(2,3)])]:
        g,h=fused_native.hist_moments(U,r,w,k,aa)
        for i,ax in enumerate(aa):
            ids=hist_logit.bins(U,ax,k)
            x,y=hist_logit.moment(ids,r,w,k**len(ax))
            np.testing.assert_array_equal(g[i],x);np.testing.assert_array_equal(h[i],y)
    C=Recipes(U).coords(U);y=(r>0).astype(float)
    a=hist_logit.candidates(C,r,y)
    b=fast_initial_stats.pairs(C[0],r)
    c=cached.screen(U,r,20604)
    cpp.setenv("CERM_FUSED_CPP","0")
    assert a==hist_logit.candidates(C,r,y)
    assert b==fast_initial_stats.pairs(C[0],r)
    assert c==cached.screen(U,r,20604)


@pytest.mark.parametrize("strategy",["histogram","fixed","logistic"])
def test_full_binary_fit_parity(cpp,strategy,tmp_path):
    X,y=load_breast_cancer(return_X_y=True)
    kwargs=dict(strategy=strategy,random_state=20605)
    m=CERMClassifier(**kwargs).fit(X[:420],y[:420]);p=m.predict_proba(X[420:])
    v=load_portable(m.export(tmp_path/"m.cerm"))
    np.testing.assert_array_equal(p,v.predict_proba(X[420:]))
    cpp.setenv("CERM_FUSED_CPP","0")
    ref=CERMClassifier(**kwargs).fit(X[:420],y[:420])
    np.testing.assert_array_equal(ref.predict_proba(X[420:]),p)


def test_full_regression_fit_parity(cpp,tmp_path):
    rng=np.random.default_rng(20606)
    X=rng.normal(size=(900,8));y=X[:,0]+X[:,1]*X[:,2]+np.sin(X[:,3])+.1*rng.normal(size=len(X))
    m=CERMRegressor(random_state=20606).fit(X[:700],y[:700]);p=m.predict(X[700:])
    v=load_portable(m.export(tmp_path/"m.cerm"))
    np.testing.assert_array_equal(p,v.predict(X[700:]))
    cpp.setenv("CERM_FUSED_CPP","0")
    ref=CERMRegressor(random_state=20606).fit(X[:700],y[:700])
    np.testing.assert_allclose(ref.predict(X[700:]),p,atol=1e-10,rtol=1e-10)


def test_opt_in_and_compiler_fallback(monkeypatch):
    A=np.ones((512,64));w=np.ones(len(A))
    monkeypatch.delenv("CERM_FUSED_CPP",raising=False)
    assert fused_native.weighted_design(A,w) is None
    monkeypatch.setenv("CERM_FUSED_CPP","1")
    monkeypatch.setenv("CERM_PERTURBATION_PYTHON","1")
    assert fused_native.weighted_design(A,w) is None
    monkeypatch.delenv("CERM_PERTURBATION_PYTHON")
    kernels._load.cache_clear()
    try:
        monkeypatch.setattr(kernels.shutil,"which",lambda _:None)
        assert fused_native.weighted_design(A,w) is None
    finally:kernels._load.cache_clear()
    np.testing.assert_allclose(hessian(A,w,np.ones(A.shape[1])),A.T@A+np.eye(A.shape[1]))
