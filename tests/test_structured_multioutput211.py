"""Multi-output profiled moments, validation, and portable regression oracles."""
import numpy as np
import pytest
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from cerm import CERMRegressor, load_portable
from cerm._internal.structured.multioutput_basis import (
    ProfileBasis, ProfileMoments, moments, schur_order, pair_scores,
    tensor_candidates, fit_multioutput_profile, penalty,
)
from cerm._internal.structured.shared_basis import SharedBasis
from cerm._internal.structured.guarded_basis import conditional_order
from cerm._internal.structured.growth import Recipes


@pytest.fixture(autouse=True)
def isolate_stage211(monkeypatch):
    monkeypatch.setenv("CERM_MULTIOUTPUT_212","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_213","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_214","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_215","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_216","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_217","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_218","off")


@pytest.mark.parametrize("outputs",[2,7,32])
def test_profile_moments_exact_nested_and_full_refit(outputs):
    rng=np.random.default_rng(21151)
    n,m,p,q=360,94,12,26
    A=np.c_[np.ones(n),rng.normal(size=(n,p-1))]
    B=np.c_[np.ones(m),rng.normal(size=(m,p-1))]
    Z=rng.normal(size=(n,q));W=rng.normal(size=(m,q))
    # nearly collinear new direction, and very differently scaled outputs
    Z[:,0]=A[:,1]+1e-8*Z[:,0];W[:,0]=B[:,1]+1e-8*W[:,0]
    Y=rng.normal(size=(n,outputs))*np.geomspace(.1,100,outputs)
    T=rng.normal(size=(m,outputs))*np.geomspace(.1,100,outputs)
    with threadpool_limits(limits=1):
        G,H,L,beta=moments(A,Y)
        stats=ProfileMoments(A,B,Y,Z,W,L,beta)
        for k in (1,4,8,16,q):
            X=np.column_stack([A,Z[:,:k]])
            V=np.column_stack([B,W[:,:k]])
            reg=np.diag(penalty(p+k))
            oracle=solve(X.T@X+reg,X.T@Y,assume_a="pos")
            np.testing.assert_allclose(stats.coefficients(k),oracle,atol=1e-9,rtol=1e-10)
            np.testing.assert_allclose(stats.predict(k),V@oracle,atol=1e-9,rtol=1e-10)
            g,h=stats.full_moments(G,H,B,W,T,k)
            J=np.vstack([X,V]);target=np.vstack([Y,T])
            np.testing.assert_allclose(g,J.T@J,atol=1e-10,rtol=1e-12)
            np.testing.assert_allclose(h,J.T@target,atol=1e-9,rtol=1e-12)
            np.testing.assert_allclose(solve(g+reg,h,assume_a="pos"),
                solve(J.T@J+reg,J.T@target,assume_a="pos"),atol=1e-9,rtol=1e-10)


@pytest.mark.parametrize("candidates",[60,270])
def test_schur_order_matches_independent_conditional_selection(candidates):
    rng=np.random.default_rng(21152)
    A=np.c_[np.ones(280),rng.normal(size=(280,11))]
    Z=rng.normal(size=(len(A),candidates))
    Z[:,0]=A[:,1]+.001*Z[:,0]
    r=rng.normal(size=(len(A),7));pen=penalty(A.shape[1])
    grad=A.T@r-rng.normal(size=(A.shape[1],r.shape[1]))*.5
    want=conditional_order(A,Z,r,np.ones(len(A)),pen,grad,12)
    assert schur_order(A,Z,r,pen,grad,12)==want


def test_pair_screen_matches_direct_output_moments():
    rng=np.random.default_rng(21153)
    X=rng.uniform(size=(300,12));C=Recipes(X).coords(X)
    r=rng.normal(size=(len(X),5))
    got=pair_scores(C,r)
    R=C[0];b=np.minimum((R*5).astype(int),4);want=[]
    for i in range(X.shape[1]):
        for j in range(i+1,X.shape[1]):
            ix=5*b[:,i]+b[:,j]
            G=np.zeros((25,r.shape[1]));np.add.at(G,ix,r)
            count=np.bincount(ix,minlength=25)+.5
            want.append((float(np.sum(G*G/count[:,None])),i,j))
    want.sort(reverse=True)
    assert [z[1:] for z in got]==[z[1:] for z in want]
    np.testing.assert_allclose([z[0] for z in got],[z[0] for z in want],rtol=1e-14,atol=1e-12)
    assert tensor_candidates(C,np.zeros_like(r),got[:4])==[]


@pytest.mark.parametrize("native",["0","1"])
def test_batched_reference_dictionary(native,monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP",native)
    rng=np.random.default_rng(21154)
    X=rng.normal(size=(1300,14));Y=np.c_[X[:,0]*X[:,1],np.sin(3*X[:,2]),X[:,3]**2,np.ones(len(X))]
    Y[:,:3]+=.2*rng.normal(size=(len(X),3))
    a=SharedBasis(21154);A=a.fit_transform(X,Y)
    b=ProfileBasis(21154);B,C=b.compile(X,Y)
    assert a.grammar.active==b.grammar.active
    np.testing.assert_array_equal(A,B)
    np.testing.assert_array_equal(b.transform(X),B)
    assert len(C)==4


def synthetic():
    rng=np.random.default_rng(21155)
    X=rng.uniform(-1,1,(1600,5))
    Y=np.c_[4*np.sin(9*X[:,0])*np.cos(3*X[:,1]),2*np.sin(6*X[:,2])+X[:,0]*X[:,1]]
    Y+=rng.normal(size=Y.shape)*.08
    return X,Y


def test_profile_mode_matches_stage209_and_portable(monkeypatch,tmp_path):
    X,Y=synthetic()
    monkeypatch.setenv("CERM_BASIS_209","guarded")
    monkeypatch.setenv("CERM_MULTIOUTPUT_211","off")
    ref=CERMRegressor(random_state=21155).fit(X[:1200],Y[:1200])
    monkeypatch.setenv("CERM_MULTIOUTPUT_211","profile")
    m=CERMRegressor(random_state=21155).fit(X[:1200],Y[:1200])
    p=m.predict(X[1200:])
    np.testing.assert_allclose(p,ref.predict(X[1200:]),atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(p,load_portable(m.export(tmp_path/"m.cerm")).predict(X[1200:]),atol=1e-12,rtol=1e-12)


def test_adaptive_refinement_full_objective_and_offset(monkeypatch,tmp_path):
    X,Y=synthetic();offset=np.c_[X[:,0]*2,X[:,1]*3]
    monkeypatch.setenv("CERM_MULTIOUTPUT_211","adaptive")
    m=CERMRegressor(random_state=21155).fit(X[:1200],Y[:1200]+offset[:1200],offset=offset[:1200])
    diag=m.fit_diagnostics_
    assert diag["multioutput_structure"]=="accepted"
    assert diag["selected_structure"]=="residual_resolution"
    A=m._engine_.basis.transform(X[:1200])
    b=m._engine_.beta
    g=A.T@(A@b-Y[:1200])+penalty(len(b))[:,None]*b
    assert np.max(abs(g))<1e-7
    p=m.predict(X[1200:],offset=offset[1200:])
    q=load_portable(m.export(tmp_path/"offset.cerm")).predict(X[1200:],offset=offset[1200:])
    np.testing.assert_allclose(p,q,atol=1e-12,rtol=1e-12)
    m.calibrate_distribution(X[1200:1400],Y[1200:1400]+offset[1200:1400],offset=offset[1200:1400])
    v=m.predict_interval(X[1400:],simultaneous=True,offset=offset[1400:])
    assert v.shape==(200,2,2) and np.all(v[...,0]<=v[...,1])


def test_rejected_profile_and_weighted_fallback(monkeypatch):
    from cerm._internal.structured import multioutput_basis
    rng=np.random.default_rng(21156)
    X=rng.normal(size=(500,6));Y=X[:,:2]+rng.normal(size=(len(X),2))*.2
    monkeypatch.setenv("CERM_BASIS_209","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_211","off")
    a=CERMRegressor(random_state=21156).fit(X,Y)
    monkeypatch.setattr(multioutput_basis,"accept",lambda *a:(False,0.,1.))
    monkeypatch.setenv("CERM_MULTIOUTPUT_211","adaptive")
    b=CERMRegressor(random_state=21156).fit(X,Y)
    assert b.fit_diagnostics_["multioutput_structure"]=="rejected"
    assert b._engine_.basis.grammar.active==a._engine_.basis.grammar.active
    np.testing.assert_allclose(a.predict(X),b.predict(X),atol=1e-11)
    w=np.linspace(.2,1.8,len(X))
    c=CERMRegressor(random_state=21156).fit(X,Y,sample_weight=w)
    assert c.fit_diagnostics_["weighted"] and "multioutput_structure" not in c.fit_diagnostics_
    assert fit_multioutput_profile(X[:100],Y[:100],21156,"profile")[0] is None
