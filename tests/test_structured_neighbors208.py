"""Independent local-moment and shared-metric nearest-neighbor oracles."""
import os
import numpy as np
import pytest
from scipy.spatial import cKDTree

from cerm import CERMRegressor, load_portable
from cerm._internal.structured import kernels, neighbors208
from cerm._internal.structured.fast_neighbors import predictions


@pytest.fixture
def native(monkeypatch):
    if os.environ.get("CERM_PERTURBATION_PYTHON")=="1":
        pytest.skip("native kernels disabled")
    if kernels._load("neighbors208.cpp") is None:
        pytest.skip("local C++ compiler unavailable")
    monkeypatch.setenv("CERM_GRAM_208","1")


@pytest.mark.parametrize("d",[1,2,4,8,16,32])
def test_shared_gram_matches_independent_weighted_ridge(native,d):
    rng=np.random.default_rng(20821)
    A=rng.normal(size=(180,d));B=rng.normal(size=(17,d));r=rng.normal(size=len(A))
    # Include duplicates, zero-distance queries and uneven k prefixes.
    A[:11]=A[0];B[0]=A[0]
    ds,ix=cKDTree(A).query(B,k=64)
    ks=(3,8,11,16,32,64)
    m,l=neighbors208.shared_bank(A,B,r,ds,ix,ks)
    for j,k in enumerate(ks):
        for i in range(len(B)):
            h=max(ds[i,k-1],1e-8);w=np.exp(-2*(ds[i,:k]/h)**2);w/=w.sum()
            Z=np.c_[np.ones(k),(A[ix[i,:k]]-B[i])/h];y=r[ix[i,:k]]
            beta=np.linalg.solve(Z.T@(w[:,None]*Z)+np.diag(np.r_[0.,np.full(d,.05)]),Z.T@(w*y))
            np.testing.assert_allclose(m[j,i],w@y,atol=1e-11,rtol=1e-11)
            np.testing.assert_allclose(l[j,i],beta[0],atol=1e-10,rtol=1e-10)


@pytest.mark.parametrize("d",[3,8,16])
def test_shared_tree_exact_and_approximate_distances(native,d):
    rng=np.random.default_rng(20822)
    A=rng.normal(size=(320,d));B=rng.normal(size=(44,d))
    scale=rng.uniform(.6,2.,d)
    E=rng.normal(size=(len(A),5));F=rng.normal(size=(len(B),5))
    L=np.c_[A/np.sqrt(d),E];M=np.c_[B/np.sqrt(d),F]
    views=((A,B),(A*scale,B*scale),(L,M))
    ref=[cKDTree(U).query(W,k=64) for U,W in views]
    for fn,args,count in [(neighbors208.dual_query,(A,B,scale,64),2),
                          (neighbors208.triple_query,(A,B,scale,E,F,64),3)]:
        q,stats=fn(*args,eps=0.)
        for a,b in zip(q,ref[:count]):
            np.testing.assert_allclose(a[0],b[0],atol=1e-12,rtol=1e-12)
            np.testing.assert_array_equal(a[1],b[1])
        assert stats[0]>=stats[1]>0 and stats[2]>0
        q,stats=fn(*args,eps=.4)
        for (ds,ix),(U,W),(exact,_) in zip(q,views,ref):
            assert np.all(ds<=1.4*exact+1e-12)
            actual=np.linalg.norm(U[ix]-W[:,None,:],axis=2)
            np.testing.assert_allclose(ds,actual,atol=1e-12,rtol=1e-12)
            assert all(len(set(x))==64 for x in ix)


def test_duplicate_tree_ties_and_zero_bandwidth(native):
    A=np.zeros((150,3));B=np.zeros((6,3));r=np.arange(len(A),dtype=float)
    scale=np.array([.6,1.,2.])
    q,_=neighbors208.dual_query(A,B,scale,64,eps=0.)
    for ds,ix in q:
        np.testing.assert_array_equal(ds,np.zeros((6,64)))
        np.testing.assert_array_equal(ix,np.broadcast_to(np.arange(64),(6,64)))
        m,l=neighbors208.shared_bank(A,B,r,ds,ix,(8,16,32,64))
        np.testing.assert_allclose(m,l,atol=1e-12)
        np.testing.assert_allclose(m[:,0],[3.5,7.5,15.5,31.5])


@pytest.mark.parametrize("d",[4,12,24])
def test_fused_family_matches_materialized_shared_queries(native,d):
    rng=np.random.default_rng(20823)
    A=rng.normal(size=(270,d));B=rng.normal(size=(64,d));r=rng.normal(size=len(A))
    scale=rng.uniform(.6,2,d);E=rng.normal(size=(len(A),5));F=rng.normal(size=(len(B),5))
    L=np.c_[A/np.sqrt(d),E];M=np.c_[B/np.sqrt(d),F]
    views=((A,B),(A*scale,B*scale),(L,M))
    ne,diag=neighbors208.triple_query(A,B,scale,E,F,64,.4)
    p,s=neighbors208.family_bank(A,B,scale,A*scale,B*scale,L,M,r,(8,16,32,64),.4)
    np.testing.assert_array_equal(s,diag)
    for pred,(U,W),q in zip(p,views,ne):
        ref=predictions(U,W,r,linear=True,quad=False,neighbors=q)
        assert pred.keys()==ref.keys()
        for k in pred:np.testing.assert_array_equal(pred[k],ref[k])
    # Two-metric family, without a learned view.
    ne,diag=neighbors208.dual_query(A,B,scale,64,.4)
    p,s=neighbors208.family_bank(A,B,scale,A*scale,B*scale,None,None,r,(8,16,32,64),.4)
    assert len(p)==2
    np.testing.assert_array_equal(s[:4],diag)
    for pred,(U,W),q in zip(p,views,ne):
        ref=predictions(U,W,r,linear=True,quad=False,neighbors=q)
        for k in pred:np.testing.assert_array_equal(pred[k],ref[k])


def test_public_fit_and_portable(native,monkeypatch,tmp_path):
    rng=np.random.default_rng(20824)
    X=rng.uniform(-1,1,(700,8));y=X[:,0]+X[:,1]*X[:,2]+np.sin(5*X[:,3])+.1*rng.normal(size=len(X))
    monkeypatch.setenv("CERM_FUSED_CPP","1")
    monkeypatch.setenv("CERM_REUSE_207","1")
    monkeypatch.setenv("CERM_VIEW_RACE_207","off")
    monkeypatch.setenv("CERM_METRIC_208","off")
    monkeypatch.setenv("CERM_GRAM_208","0")
    ref=CERMRegressor(random_state=20824).fit(X[:600],y[:600]).predict(X[600:])
    monkeypatch.setenv("CERM_GRAM_208","1")
    m=CERMRegressor(random_state=20824).fit(X[:600],y[:600])
    np.testing.assert_allclose(m.predict(X[600:]),ref,atol=1e-9,rtol=1e-9)
    monkeypatch.setenv("CERM_METRIC_208","fused")
    m=CERMRegressor(random_state=20824).fit(X[:600],y[:600])
    assert m._engine_.m.neighbor_share_208
    p=m.predict(X[600:])
    assert np.isfinite(p).all()
    np.testing.assert_array_equal(p,load_portable(m.export(tmp_path/"m.cerm")).predict(X[600:]))


def test_compiler_free_fallback(monkeypatch):
    A=np.ones((300,4));B=A[:65];r=np.arange(len(A),dtype=float)
    ds,ix=cKDTree(A).query(B,k=64)
    monkeypatch.setenv("CERM_GRAM_208","1")
    monkeypatch.setenv("CERM_METRIC_208","fused")
    monkeypatch.setenv("CERM_PERTURBATION_PYTHON","1")
    assert neighbors208.shared_bank(A,B,r,ds,ix,(8,16,32,64)) is None
    assert neighbors208.dual_query(A,B,np.ones(4),64) is None
    assert neighbors208.family_bank(A,B,np.ones(4),A,B,None,None,r,(8,16,32,64),.4) is None
    p=predictions(A,B,r,linear=True,quad=False,neighbors=(ds,ix))
    assert all(np.isfinite(x).all() for x in p.values())


def test_native_buffer_shape_and_index_guards(monkeypatch):
    monkeypatch.setenv("CERM_GRAM_208","1")
    A=np.ones((80,4));B=A[:8];r=np.arange(len(A),dtype=float)
    ds,ix=cKDTree(A).query(B,k=64)
    assert neighbors208.shared_bank(A,B,r,ds,ix,(8,65)) is None
    assert neighbors208.shared_bank(A,B,r,ds,ix,(16,8)) is None
    assert neighbors208.shared_bank(A,B,r,ds,ix+len(A),(8,64)) is None
    assert neighbors208.shared_bank(A,B,r,ds[:1],ix,(8,64)) is None
    assert neighbors208.shared_bank(A,B,r[:-1],ds,ix,(8,64)) is None
    assert neighbors208.dual_query(A,B,np.ones(4),81) is None
    assert neighbors208.dual_query(A,B,np.ones(3),64) is None
    assert neighbors208.dual_query(A,B,np.ones(4),64,leaf=0) is None
    assert neighbors208.dual_query(A,B,np.ones(4),64,eps=-1) is None
    assert neighbors208.triple_query(A,B,np.ones(4),A,B[:1],64) is None
    assert neighbors208.family_bank(A,B,np.ones(4),A,B,None,None,r,(),.4) is None
    assert neighbors208.family_bank(A,B,np.ones(4),A,B,None,None,r,(8,65),.4) is None
