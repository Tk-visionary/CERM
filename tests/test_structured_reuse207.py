"""Stage207 exact-statistic oracles and explicitly approximate view screening."""
import os
import numpy as np
import pytest

from cerm import CERMClassifier, CERMRegressor, load_portable
from cerm._internal.structured import kernels, reuse207
from cerm._internal.structured.linear_algebra import chol
from cerm._internal.structured.optimizers import hessian, pcg
from cerm._internal.structured.losses import LOGISTIC
from cerm._internal.structured.view_race207 import shortlist


@pytest.fixture
def native(monkeypatch):
    if os.environ.get("CERM_PERTURBATION_PYTHON")=="1":
        pytest.skip("native kernels disabled")
    if kernels._load("curvature207.cpp") is None:
        pytest.skip("local C++ compiler unavailable")
    monkeypatch.setenv("CERM_CURVATURE_207","native")


@pytest.mark.parametrize("n,p",[(512,40),(1000,71),(2000,130)])
def test_native_curvature_and_pcg_against_dense(native,n,p):
    rng=np.random.default_rng(20701)
    A=rng.normal(size=(n,p));A[:,0]=1
    w=rng.uniform(.001,.25,n);pen=np.full(p,.5);pen[0]=1e-6
    g=rng.normal(size=p);d=rng.normal(size=p)
    H=A.T@(w[:,None]*A)+np.diag(pen)
    np.testing.assert_allclose(hessian(A,w,pen),H,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(reuse207.native_action(A,w,d,pen),H@d,rtol=1e-10,atol=1e-10)
    L=chol(.125*A.T@A+np.diag(pen))
    x,it,ok=pcg(A,w,pen,g,L,limit=40,rtol=1e-10)
    assert ok and 0<it<=40
    assert np.linalg.norm(H@x-g)<=1e-9*max(1.,np.linalg.norm(g))
    np.testing.assert_allclose(x,np.linalg.solve(H,g),rtol=1e-8,atol=1e-10)
    _,_,ok=pcg(A,w,pen,g,L,limit=1,rtol=1e-12)
    assert not ok
    x,it,ok=pcg(A,w,pen,np.zeros(p),L)
    assert ok and it==0
    np.testing.assert_array_equal(x,np.zeros(p))


def test_auto_dispatch_and_fallback(monkeypatch):
    A=np.ones((512,40));w=np.ones(len(A));pen=np.ones(A.shape[1])
    monkeypatch.setenv("CERM_CURVATURE_207","auto")
    monkeypatch.setattr(reuse207,"optimized_blas",lambda:True)
    assert reuse207.native_gram(A,w,pen) is None
    monkeypatch.setenv("CERM_CURVATURE_207","native")
    monkeypatch.setenv("CERM_PERTURBATION_PYTHON","1")
    assert reuse207.native_gram(A,w,pen) is None
    assert reuse207.native_pcg(A,w,pen,pen,np.eye(len(pen)),3,1e-8) is None
    np.testing.assert_allclose(hessian(A,w,pen),A.T@A+np.eye(len(pen)))


@pytest.mark.parametrize("mode",["scale","add"])
def test_inner_factor_reuse(mode,monkeypatch):
    rng=np.random.default_rng(20702)
    A=rng.normal(size=(320,24));B=rng.normal(size=(80,24))
    c=rng.normal(size=24)*.3;v=rng.integers(0,2,size=len(B));pen=np.full(len(c),.5)
    _,w=LOGISTIC.newton_terms(np.zeros(len(A)),A@c)
    L=chol(A.T@(w[:,None]*A)+np.diag(pen))
    monkeypatch.setenv("CERM_FINAL_REUSE_207",mode)
    Q=reuse207.final_preconditioner(A,B,v,c,pen,L)
    if mode=="scale":
        np.testing.assert_array_equal(Q,L*np.sqrt((len(A)+len(B))/len(A)))
    else:
        _,w=LOGISTIC.newton_terms(v,B@c)
        np.testing.assert_allclose(Q@Q.T,L@L.T+B.T@(w[:,None]*B),rtol=1e-11,atol=1e-11)
    assert np.all(np.diag(Q)>0)


def test_cached_design_preserves_final_regional_columns(monkeypatch,tmp_path):
    rng=np.random.default_rng(20703)
    X=rng.normal(size=(650,10));y=X[:,0]+np.sin(X[:,1])+X[:,2]*X[:,3]+.1*rng.normal(size=len(X))
    monkeypatch.setenv("CERM_VIEW_RACE_207","off")
    monkeypatch.setenv("CERM_REUSE_207","0")
    ref=CERMRegressor(random_state=20703).fit(X[:550],y[:550]);p=ref.predict(X[550:])
    monkeypatch.setenv("CERM_REUSE_207","1")
    m=CERMRegressor(random_state=20703).fit(X[:550],y[:550])
    q=m.predict(X[550:])
    np.testing.assert_allclose(p,q,rtol=1e-10,atol=1e-10)
    np.testing.assert_array_equal(q,load_portable(m.export(tmp_path/"m.cerm")).predict(X[550:]))


def test_adaptive_view_shortlist_reuses_queries_and_scores_all_rows():
    rng=np.random.default_rng(20704)
    n,m=600,420
    U=rng.normal(size=(n,7));W=rng.normal(size=(m,7))
    r=U[:,0]+U[:,1]*.2;e=W[:,0]+W[:,1]*.2
    geos=[(("raw","subset",(j,)),U[:,j:j+1],W[:,j:j+1]) for j in range(7)]
    geos.append((("raw",),U,W))
    result=shortlist(geos,r,e,.4,20704)
    best,pool,diag=result
    assert 4<=diag["full_views"]<=6
    assert diag["queries"]==diag["pilot"]*len(geos)+(m-diag["pilot"])*diag["full_views"]
    assert diag["queries"]<diag["full_queries"]
    assert all(len(p)==m for _,_,p,_ in pool)
    assert best[0]>=0
    assert shortlist([(k,a,b[:100]) for k,a,b in geos],r,e[:100],.4,20704) is None


def test_histogram_full_row_fit_with_reused_curvature(monkeypatch,tmp_path):
    rng=np.random.default_rng(20705)
    X=rng.normal(size=(1200,18))
    y=(X[:,0]+X[:,1]*X[:,2]+.25*rng.normal(size=len(X))>0).astype(int)
    monkeypatch.setenv("CERM_REUSE_207","0")
    monkeypatch.setenv("CERM_CURVATURE_207","off")
    monkeypatch.setenv("CERM_FINAL_REUSE_207","off")
    p=CERMClassifier(random_state=20705).fit(X[:1000],y[:1000]).predict_proba(X[1000:])
    monkeypatch.setenv("CERM_REUSE_207","1")
    monkeypatch.setenv("CERM_CURVATURE_207","auto")
    monkeypatch.setenv("CERM_FINAL_REUSE_207","scale")
    m=CERMClassifier(random_state=20705).fit(X[:1000],y[:1000])
    q=m.predict_proba(X[1000:])
    np.testing.assert_allclose(p,q,atol=1e-7,rtol=1e-7)
    np.testing.assert_array_equal(q,load_portable(m.export(tmp_path/"m.cerm")).predict_proba(X[1000:]))
