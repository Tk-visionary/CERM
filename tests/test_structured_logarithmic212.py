"""Stage212: exact sparse moments and polylogarithmic structure-only pilots."""
import math
import numpy as np
import pytest
from scipy.linalg import solve
from cerm import CERMRegressor, load_portable
from cerm._internal.structured.growth import hats, lattice, Recipes
from cerm._internal.structured.guarded_basis import penalty
from cerm._internal.structured.logarithmic_search import (
    spline_stats, spline_normalization, native_pair_scores,
    pilot_rows, uniform_pilot, final_moments,
)
from cerm._internal.structured.multioutput_basis import pair_scores, ProfileBasis, ProfileMoments, moments


@pytest.fixture(autouse=True)
def isolate_stage212(monkeypatch):
    monkeypatch.setenv("CERM_MULTIOUTPUT_213","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_214","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_215","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_216","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_217","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_218","off")


@pytest.mark.parametrize("native",["0","1"])
@pytest.mark.parametrize("tensor,k",[(False,17),(True,5),(True,9)])
def test_sparse_moments_and_normalization_match_dense(native,tensor,k,monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP",native)
    rng=np.random.default_rng(21251);n=511
    t=rng.uniform(-.1,1.1,n);t[:3]=[0.,1.,.5]
    u=rng.uniform(-.1,1.1,n) if tensor else None
    r=rng.normal(size=(n,7))*np.geomspace(.01,10,7)
    B=lattice(t,u,k) if tensor else hats(t,k)
    G,H=spline_stats(t,u,r,k)
    np.testing.assert_allclose(G,B.T@B,atol=2e-12,rtol=1e-13)
    np.testing.assert_allclose(H,B.T@r,atol=2e-12,rtol=1e-13)
    for c in (rng.normal(size=B.shape[1]),np.ones(B.shape[1]),np.ones(B.shape[1])+1e-8*rng.normal(size=B.shape[1])):
        mu,sd=spline_normalization(G,c,n);f=B@c
        np.testing.assert_allclose(mu,f.mean(),atol=2e-14)
        np.testing.assert_allclose(sd,f.std(),atol=2e-15,rtol=1e-8)


def test_native_pair_moments_many_outputs(monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP","1")
    rng=np.random.default_rng(21252)
    X=rng.uniform(size=(300,17));C=Recipes(X).coords(X);r=rng.normal(size=(len(X),32))
    a=pair_scores(C,r);b=native_pair_scores(C[0],r)
    if b is None:pytest.skip("optional compiler unavailable")
    assert [z[1:] for z in a]==[z[1:] for z in b]
    np.testing.assert_allclose([z[0] for z in a],[z[0] for z in b],rtol=1e-13,atol=1e-11)


def test_spline_buffer_validation():
    with pytest.raises(ValueError):spline_stats(np.ones(5),None,np.ones((4,2)),5)
    with pytest.raises(ValueError):spline_stats(np.ones(5),np.ones(4),np.ones((5,2)),5)
    with pytest.raises(ValueError):spline_stats(np.ones(5),None,np.ones((5,2)),18)
    with pytest.raises(ValueError):spline_stats(np.array([0.,np.nan]),None,np.ones((2,2)),5)


def test_pilot_budget_and_floyd_sampler():
    for n in (256,2048,8192,32768,65536,100000,1000000000):
        m=pilot_rows(n)
        cap=min(n,max(1024,math.ceil(32*math.log2(n)**2)))
        assert m==(n if cap>=.35*n else cap)
        if m<n:
            a=uniform_pilot(n,m,21253)
            assert len(a)==m and 0<=a[0]<=a[-1]<n
            assert np.all(np.diff(a)>0)
            np.testing.assert_array_equal(a,uniform_pilot(n,m,21253))
    # Population-size-independent sampling, including small edge cases.
    np.testing.assert_array_equal(uniform_pilot(5,5,0),np.arange(5))
    assert len(uniform_pilot(100,0,0))==0
    with pytest.raises(ValueError):uniform_pilot(4,5,0)
    # Exact support on a small population, sanity-check inclusion symmetry.
    counts=np.zeros(5,int)
    for seed in range(1000):counts[uniform_pilot(5,2,seed)]+=1
    assert np.all(abs(counts-400)<65)


def test_batched_gram_and_block_factor():
    rng=np.random.default_rng(21254)
    X=rng.normal(size=(850,12));Y=rng.normal(size=(850,5));a,b=np.arange(650),np.arange(650,850)
    basis=ProfileBasis(21254);A,C,G,H=basis.compile(X[a],Y[a],reuse_moments=True)
    B=basis.transform(X[b]);Z=rng.normal(size=(len(a),12));W=rng.normal(size=(len(b),12))
    np.testing.assert_allclose(G,A.T@A,atol=1e-10,rtol=1e-13)
    np.testing.assert_allclose(H,A.T@Y[a],atol=1e-10,rtol=1e-13)
    _,_,L,beta=moments(A,Y[a]);stats=ProfileMoments(A,B,Y[a],Z,W,L,beta)
    for q in (1,4,12):
        J=np.column_stack([A,Z[:,:q]])
        F=stats.factor(L,q)
        np.testing.assert_allclose(F@F.T,J.T@J+np.diag(penalty(J.shape[1])),atol=2e-10,rtol=1e-12)
    z,gm,scale=final_moments(basis,X,Y,block=61)
    A=basis.transform(X);H=A.T@Y
    np.testing.assert_allclose(z,solve(A.T@A+np.diag(penalty(A.shape[1])),H,assume_a="pos"),atol=1e-10,rtol=1e-10)
    assert gm<=1e-7+1e-9*scale


def make_data(n):
    rng=np.random.default_rng(21255);X=rng.uniform(-1,1,(n,5))
    Y=np.c_[4*np.sin(9*X[:,0])*np.cos(3*X[:,1]),2*np.sin(6*X[:,2])+X[:,0]*X[:,1]]
    Y+=rng.normal(size=Y.shape)*.08
    return X,Y


def test_exact_mode_preserves_stage211(monkeypatch):
    X,Y=make_data(1600)
    monkeypatch.setenv("CERM_MULTIOUTPUT_211","adaptive")
    monkeypatch.setenv("CERM_MULTIOUTPUT_212","off")
    a=CERMRegressor(random_state=21155).fit(X[:1200],Y[:1200])
    monkeypatch.setenv("CERM_MULTIOUTPUT_212","exact")
    b=CERMRegressor(random_state=21155).fit(X[:1200],Y[:1200])
    assert a.fit_diagnostics_["selected_structure"]==b.fit_diagnostics_["selected_structure"]
    assert a.fit_diagnostics_["basis_width"]==b.fit_diagnostics_["basis_width"]
    np.testing.assert_allclose(a.predict(X[1200:]),b.predict(X[1200:]),rtol=1e-9,atol=1e-9)


def test_log_pilot_refits_all_rows_and_portable(monkeypatch,tmp_path):
    X,Y=make_data(21500);n=21000
    monkeypatch.setenv("CERM_MULTIOUTPUT_212","log")
    m=CERMRegressor(random_state=21255).fit(X[:n],Y[:n])
    diag=m.fit_diagnostics_
    assert diag["logarithmic_pilot"] and diag["search_rows"]==pilot_rows(n)<n
    assert diag["multioutput_structure"]=="accepted"
    A=m._engine_.basis.transform(X[:n]);b=m._engine_.beta
    grad=A.T@(A@b-Y[:n])+penalty(len(b))[:,None]*b
    assert np.max(abs(grad))<1e-7
    p=m.predict(X[n:])
    q=load_portable(m.export(tmp_path/"log.cerm")).predict(X[n:])
    np.testing.assert_allclose(p,q,atol=1e-12,rtol=1e-12)


def test_log_rejection_small_and_weighted_paths(monkeypatch):
    from cerm._internal.structured import multioutput_basis
    X,Y=make_data(21000)
    monkeypatch.setenv("CERM_BASIS_209","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_211","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_212","off")
    monkeypatch.setattr(multioutput_basis,"accept",lambda *a:(False,0.,1.))
    monkeypatch.setenv("CERM_MULTIOUTPUT_212","log")
    b=CERMRegressor(random_state=21256).fit(X,Y)
    assert b.fit_diagnostics_["multioutput_structure"]=="rejected"
    assert b.fit_diagnostics_["logarithmic_pilot"]
    assert b.fit_diagnostics_["sampled_reference_fallback"]
    ix=uniform_pilot(len(X),pilot_rows(len(X)),21256+2121)
    ref=ProfileBasis(21256);ref.fit_transform(X[ix],Y[ix])
    assert b._engine_.basis.grammar.active==ref.grammar.active
    A=b._engine_.basis.transform(X);coef=b._engine_.beta
    g=A.T@(A@coef-Y)+penalty(len(coef))[:,None]*coef
    assert np.max(abs(g))<1e-7
    c=CERMRegressor(random_state=21256).fit(X[:500],Y[:500])
    assert c.fit_diagnostics_["search_rows"]==500 and not c.fit_diagnostics_["logarithmic_pilot"]
    d=CERMRegressor().fit(X[:500],Y[:500],sample_weight=np.linspace(.2,1.8,500))
    assert d.fit_diagnostics_["weighted"] and "logarithmic_pilot" not in d.fit_diagnostics_
