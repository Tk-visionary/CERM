"""Independent row-partition and original quadratic objective oracles."""
import numpy as np
import pytest
from cerm import CERMRegressor, load_portable
from cerm._internal.structured.guarded_basis import penalty
from cerm._internal.structured.linear_algebra import chol,inv
from cerm._internal.structured.logarithmic_search import final_moments,pilot_rows,uniform_pilot
from cerm._internal.structured.moment_ledger import MomentLedger,complement_blocks
from cerm._internal.structured.multioutput_basis import (
    ProfileBasis,ProfileMoments,fit_multioutput_profile,fit_logarithmic_multioutput,
)


@pytest.fixture(autouse=True)
def isolate_stage215(monkeypatch):
    monkeypatch.setenv("CERM_MULTIOUTPUT_216","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_217","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_218","off")


@pytest.mark.parametrize("block",[1,17,4096])
@pytest.mark.parametrize("mode",["empty","mixed","all"])
def test_complement_counts_each_row_once(block,mode):
    rng=np.random.default_rng(21561);n=137
    X=np.arange(n)[:,None];Y=np.c_[X[:,0]*2,X[:,0]*3]
    ids=np.arange(n) if mode=="all" else np.empty(0,dtype=int) if mode=="empty" else np.sort(rng.choice(n,47,replace=False))
    parts=list(complement_blocks(X,Y,ids,block))
    actual=np.concatenate([a[:,0] for a,b in parts]) if parts else np.empty(0,dtype=int)
    expect=np.setdiff1d(np.arange(n),ids)
    np.testing.assert_array_equal(actual,expect)
    for a,b in parts:
        assert 0<len(a)<=block
        np.testing.assert_array_equal(b,np.c_[a[:,0]*2,a[:,0]*3])


def test_invalid_partitions_and_ledger_shapes():
    X=np.arange(30)[:,None];Y=X.copy()
    for ids in (np.array([2,1]),np.array([2,2]),np.array([-1]),np.array([30]),np.array([1.2])):
        with pytest.raises(ValueError):list(complement_blocks(X,Y,ids))
    for a,b,n in ((np.ones((2,3)),np.ones((2,1)),4),(np.eye(2),np.ones((3,1)),4),
                  (np.eye(2),np.ones((2,1)),-1),(np.eye(2),np.ones((2,1)),1.5)):
        with pytest.raises(ValueError):MomentLedger(a,b,n)
    G=np.eye(2);H=np.ones((2,1));M=MomentLedger(G,H,10)
    G[:]=0;H[:]=0
    g,h=M.start(2,1);np.testing.assert_array_equal(g,np.eye(2));np.testing.assert_array_equal(h,np.ones((2,1)))
    g[:]=0;h[:]=0
    np.testing.assert_array_equal(M.start(2,1)[0],np.eye(2))
    with pytest.raises(ValueError):M.start(3,1)


@pytest.mark.parametrize("offset",[0.,1e7])
def test_affine_initial_response_matches_direct(offset):
    rng=np.random.default_rng(21562);X=rng.normal(size=(1300,8))
    Y=offset+np.c_[X[:,0]*X[:,1],np.sin(4*X[:,2]),X[:,3]]+.1*rng.normal(size=(len(X),3))
    a=ProfileBasis(21562);b=ProfileBasis(21562)
    A,C,G,H=a.compile(X,Y,reuse_moments=True)
    U,D,Q,V=b.compile(X,Y,reuse_moments=True,reuse_response=True)
    assert a.grammar.active==b.grammar.active
    np.testing.assert_array_equal(A,U)
    np.testing.assert_allclose(G,Q,atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(H,V,atol=1e-12,rtol=1e-12)


def test_selected_rhs_and_nested_profile_reuse():
    rng=np.random.default_rng(21563);n=1800;p=12;q=24;k=5
    A=np.c_[np.ones(n),rng.normal(size=(n,p-1))]
    Z=rng.normal(size=(n,q));Z[:,0]=A[:,2]+.01*Z[:,0]
    Y=100.+rng.normal(size=(n,k))*np.geomspace(.1,10,k)
    B=rng.normal(size=(300,p));W=rng.normal(size=(300,q));Yb=rng.normal(size=(300,k))
    G=A.T@A;H=A.T@Y;L=chol(G+np.diag(penalty(p)));beta=inv(L,H)
    a=ProfileMoments(A,B,Y,Z,W,L,beta)
    residual=Z.T@(Y-A@beta)
    b=ProfileMoments(A,B,Y,Z,W,L,beta,residual_rhs=residual)
    np.testing.assert_allclose(b.rhs,Z.T@Y,atol=1e-10,rtol=1e-12)
    for size in (4,8,16,24):
        J=np.column_stack([A,Z[:,:size]]);K=np.column_stack([B,W[:,:size]])
        direct=inv(chol(J.T@J+np.diag(penalty(p+size))),J.T@Y)
        np.testing.assert_allclose(b.coefficients(size),direct,atol=1e-9,rtol=1e-10)
        np.testing.assert_allclose(a.predict(size),b.predict(size),atol=1e-9,rtol=1e-10)
        g,h=b.full_moments(G,H,B,W,Yb,size)
        np.testing.assert_allclose(g,J.T@J+K.T@K,atol=1e-10,rtol=1e-12)
        np.testing.assert_allclose(h,J.T@Y+K.T@Yb,atol=1e-10,rtol=1e-12)


def make_data(n,seed=21564):
    rng=np.random.default_rng(seed);X=rng.uniform(-1,1,(n,5))
    Y=np.c_[4*np.sin(9*X[:,0])*np.cos(3*X[:,1]),2*np.sin(6*X[:,2])+X[:,0]*X[:,1]]
    Y+=rng.normal(size=Y.shape)*.08
    return X,Y


@pytest.mark.parametrize("discovery",["compiled","moment"])
@pytest.mark.parametrize("first_only",[False,True])
def test_accepted_pilot_ledger_matches_full_dictionary(discovery,first_only,monkeypatch):
    from cerm._internal.structured import multioutput_basis as mb
    X,Y=make_data(1800)
    if first_only:
        calls=[]
        def guard(*args):
            calls.append(1)
            return len(calls)==1,1.,0.
        monkeypatch.setattr(mb,"accept",guard)
    selected,diag=fit_multioutput_profile(X,Y,21564,"log",selection_only=True,discovery=discovery,ledger=True)
    basis,M,_=selected
    assert M.rows==len(X)
    assert diag["selected_structure"]==("reference" if first_only else "residual_resolution")
    A=basis.transform(X)
    np.testing.assert_allclose(M.gram,A.T@A,atol=1e-8,rtol=1e-11)
    np.testing.assert_allclose(M.rhs,A.T@Y,atol=1e-8,rtol=1e-11)


def test_complement_refit_independent_dense_oracle():
    X,Y=make_data(4100);ix=uniform_pilot(len(X),1171,21565)
    basis=ProfileBasis(21565);A,C,G,H=basis.compile(X[ix],Y[ix],reuse_moments=True)
    M=MomentLedger(G,H,len(ix))
    B=basis.transform(X);direct=inv(chol(B.T@B+np.diag(penalty(B.shape[1]))),B.T@Y)
    for block in (97,4096):
        seen=[]
        def render(C):
            seen.append(len(C[0]));return basis.grammar.matrix(C,basis.grammar.active)
        z,gm,scale=final_moments(basis,X,Y,block=block,renderer=render,ledger=M,pilot_indices=ix)
        assert sum(seen)==len(X)-len(ix) and max(seen)<=block
        np.testing.assert_allclose(z,direct,atol=1e-10,rtol=1e-10)
        np.testing.assert_allclose(M.gram,A.T@A,atol=1e-10,rtol=1e-12)
        assert gm<=1e-7+1e-9*scale
    with pytest.raises(ValueError):final_moments(basis,X,Y,ledger=M,pilot_indices=ix[:-1])
    with pytest.raises(ValueError):final_moments(basis,X,Y,pilot_indices=ix)


@pytest.mark.parametrize("mode",["compiled","moment"])
def test_sampled_fit_matches_stage214_and_portable(mode,monkeypatch,tmp_path):
    n=21000;X,Y=make_data(n+400,21566)
    monkeypatch.setenv("CERM_MULTIOUTPUT_214",mode)
    monkeypatch.setenv("CERM_MULTIOUTPUT_215","off")
    a=CERMRegressor(random_state=21566).fit(X[:n],Y[:n])
    monkeypatch.setenv("CERM_MULTIOUTPUT_215",mode)
    b=CERMRegressor(random_state=21566).fit(X[:n],Y[:n])
    d=b.fit_diagnostics_
    assert d["exact_moment_ledger"] and d["reused_fit_rows"]==pilot_rows(n)
    assert d["refit_rows"]==n-pilot_rows(n)
    assert d["selected_structure"]==a.fit_diagnostics_["selected_structure"]
    assert d["basis_width"]==a.fit_diagnostics_["basis_width"]
    np.testing.assert_allclose(a.predict(X[n:]),b.predict(X[n:]),atol=1e-9,rtol=1e-9)
    if mode=="moment":
        assert sum(z["reused_response_columns"] for z in d["discovery213"])>0
    V=b._engine_.basis.transform(X[:n]);beta=b._engine_.beta
    grad=V.T@(V@beta-Y[:n])+penalty(len(beta))[:,None]*beta
    assert np.max(abs(grad))<1e-7
    p=b.predict(X[n:])
    np.testing.assert_allclose(p,load_portable(b.export(tmp_path/"m.cerm")).predict(X[n:]),atol=1e-12,rtol=1e-12)


def test_rejected_enrichment_still_carries_reference_moments(monkeypatch):
    from cerm._internal.structured import multioutput_basis as mb
    n=21000;X,Y=make_data(n,21567)
    monkeypatch.setattr(mb,"accept",lambda *a:(False,0.,1.))
    a,_=fit_logarithmic_multioutput(X,Y,21567,"log",discovery="moment")
    b,d=fit_logarithmic_multioutput(X,Y,21567,"log",discovery="moment",ledger=True)
    assert d["sampled_reference_fallback"] and d["exact_moment_ledger"]
    assert d["refit_rows"]==n-pilot_rows(n)
    np.testing.assert_allclose(a[0].transform(X[:400])@a[1],b[0].transform(X[:400])@b[1],atol=1e-10,rtol=1e-10)
    V=b[0].transform(X);beta=b[1]
    assert np.max(abs(V.T@(V@beta-Y)+penalty(len(beta))[:,None]*beta))<1e-7


def test_large_location_keeps_direct_response(monkeypatch):
    from cerm._internal.structured import multioutput_basis as mb
    X,Y=make_data(1800);Y+=1e7
    monkeypatch.setattr(mb,"accept",lambda *a:(True,1.,0.))
    a,d=fit_multioutput_profile(X,Y,21568,"log",selection_only=True,discovery="moment",ledger=True)
    basis,M,_=a;V=basis.transform(X)
    assert d["discovery213"] and all(z["reused_response_columns"]==0 for z in d["discovery213"])
    np.testing.assert_allclose(M.gram,V.T@V,atol=1e-8,rtol=1e-11)
    np.testing.assert_allclose(M.rhs,V.T@Y,atol=1e-3,rtol=1e-11)


def test_full_row_and_weighted_paths(monkeypatch):
    X,Y=make_data(1000)
    monkeypatch.setenv("CERM_MULTIOUTPUT_215","moment")
    a=CERMRegressor().fit(X,Y)
    assert not a.fit_diagnostics_["logarithmic_pilot"]
    assert not a.fit_diagnostics_["exact_moment_ledger"]
    assert a.fit_diagnostics_["refit_rows"]==0
    b=CERMRegressor().fit(X,Y,sample_weight=np.linspace(.5,1.5,len(X)))
    assert b.fit_diagnostics_["weighted"] and "exact_moment_ledger" not in b.fit_diagnostics_
