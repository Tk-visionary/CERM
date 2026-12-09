"""Stage214: independent dense oracles for sparse sketch moments and fit."""
import numpy as np
import pytest
from cerm import CERMRegressor, load_portable
from cerm._internal.structured.growth import Recipes, hats, lattice
from cerm._internal.structured.guarded_basis import penalty
from cerm._internal.structured.multioutput_basis import (
    tensor_candidates, univariate_candidates, schur_order, fit_multioutput_profile,
)
from cerm._internal.structured.moment_discovery import (
    ShapeMoments, buckets, dense_sketch, candidate_moments,
    CompiledDictionary, encode_candidates, moment_order, greedy_moments,
)
from cerm._internal.structured.logarithmic_search import pilot_rows


@pytest.fixture(autouse=True)
def isolate_stage214(monkeypatch):
    monkeypatch.setenv("CERM_MULTIOUTPUT_215","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_216","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_217","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_218","off")


def dense_hash(ids,sign,b):
    S=np.zeros((b,len(ids)))
    S[ids,np.arange(len(ids))]=sign
    return S


@pytest.mark.parametrize("native",["0","1"])
def test_candidate_moments_and_renderer_against_original_grammar(native,monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP",native)
    rng=np.random.default_rng(21461);n=1200;d=6
    X=rng.normal(size=(n,d));r=rng.normal(size=(n,7))
    X[:3,0]=[-50.,0.,50.]
    g=Recipes(X);C=g.coords(X)
    w=np.eye(d)[0]
    recs=[("one",),("raw",1),("rank",0),("hinge",1,.125),("quad",0,1)]
    recs+=tensor_candidates(C,r,[(1.,0,1)],(5,9),sparse=True)
    recs+=univariate_candidates(C,r,sparse=True)
    # Deliberately clipped shapes, not eligible for linear contraction.
    recs += [("tensor",0,0,1,5,rng.normal(size=25),.2,.025),
             ("proj",1,w,np.linspace(-2.,2.,17),rng.normal(size=17),.1,.02)]
    V=g.matrix(C,recs);ids,sign=buckets(n,128,21461);S=dense_hash(ids,sign,128)
    a,diag,h=candidate_moments(C,recs,r,ids,sign,128,g.eval)
    np.testing.assert_allclose(a,S@V,atol=2e-11,rtol=2e-12)
    np.testing.assert_allclose(diag,np.sum(V*V,axis=0),atol=2e-10,rtol=2e-12)
    np.testing.assert_allclose(h,V.T@r,atol=2e-10,rtol=2e-12)
    np.testing.assert_allclose(dense_sketch(V,ids,sign,128),S@V,atol=2e-11)
    D=CompiledDictionary(recs,d,g.eval)
    np.testing.assert_allclose(D(C),V,atol=2e-12,rtol=2e-12)
    # Reuse encoding on independent blocks with the same fitted coordinates.
    np.testing.assert_allclose(D(tuple(z[81:270] for z in C)),V[81:270],atol=2e-12,rtol=2e-12)


@pytest.mark.parametrize("native",["0","1"])
@pytest.mark.parametrize("tensor,k",[(True,5),(True,9),(False,17)])
def test_fused_sparse_support_statistics(native,tensor,k,monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP",native)
    rng=np.random.default_rng(21462);n=911
    t=rng.uniform(-.2,1.2,n);t[:3]=[0.,.5,1.]
    u=rng.uniform(-.2,1.2,n) if tensor else None
    r=rng.normal(size=(n,5))
    shape=ShapeMoments(r,21462,width=128)
    G,H,S=shape.spline(t,u,k)
    B=lattice(t,u,k) if tensor else hats(t,k)
    J=dense_hash(shape.ids,shape.sign,shape.b)
    np.testing.assert_allclose(G,B.T@B,atol=2e-12,rtol=1e-12)
    np.testing.assert_allclose(H,B.T@r,atol=2e-12,rtol=1e-12)
    np.testing.assert_allclose(S,J@B,atol=2e-12,rtol=1e-12)


@pytest.mark.parametrize("native",["0","1"])
def test_cached_shape_contraction_and_clipping_fallback(native,monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP",native)
    rng=np.random.default_rng(21463);n=1600
    X=rng.normal(size=(n,5));g=Recipes(X);C=g.coords(X)
    r=np.c_[np.sin(4*X[:,0]),X[:,0]*X[:,1]]
    shape=ShapeMoments(r,21463,width=128)
    recs=tensor_candidates(C,r,[(1.,0,1)],(5,9),sparse=True,mass=768,shape=shape)
    recs+=univariate_candidates(C,r,sparse=True,mass=768,shape=shape)
    clip=("tensor",0,0,1,5,np.linspace(-4.,4.,25),0.,.02)
    G,H,S=shape.spline(C[0][:,0],C[0][:,1],5)
    shape.retain(clip,G,H,S,n)
    assert id(clip) not in shape.cache
    recs.append(clip)
    a,d,h,reused=shape.moments(C,recs,g.eval)
    V=g.matrix(C,recs);J=dense_hash(shape.ids,shape.sign,shape.b)
    assert 0<reused<len(recs)
    np.testing.assert_allclose(a,J@V,atol=2e-11,rtol=2e-12)
    np.testing.assert_allclose(d,np.sum(V*V,axis=0),atol=2e-9,rtol=2e-12)
    np.testing.assert_allclose(h,V.T@r,atol=2e-9,rtol=2e-12)


@pytest.mark.parametrize("q",[60,270])
def test_identity_sketch_matches_full_conditional_order(q):
    rng=np.random.default_rng(21464);n=400;d=24
    X=rng.normal(size=(n,d));g=Recipes(X);C=g.coords(X)
    A=np.c_[np.ones(n),C[1][:,:10]];pen=penalty(A.shape[1])
    r=rng.normal(size=(n,4));beta=rng.normal(size=(A.shape[1],4))
    recs=[("quad",i,j) for i in range(d) for j in range(i,d)][:q]
    Z=g.matrix(C,recs);shape=ShapeMoments(r,21464)
    assert shape.b==n
    np.testing.assert_array_equal(shape.ids,np.arange(n))
    np.testing.assert_array_equal(shape.sign,np.ones(n))
    want=schur_order(A,Z,r,pen,A.T@r-pen[:,None]*beta,12)
    got,diag=moment_order(A,C,recs,r,beta,pen,12,g.eval,shape)
    assert got==want and diag["zero_sketch_columns"]==0


def test_greedy_moment_surrogate_matches_direct_schur():
    rng=np.random.default_rng(21465);n,p,q,k=190,8,30,4
    A=np.c_[np.ones(n),rng.normal(size=(n,p-1))];Z=rng.normal(size=(n,q))
    Z[:,0]=A[:,2]+.0001*Z[:,0]
    G=A.T@A;C=A.T@Z;Q=Z.T@Z
    h=rng.normal(size=(q,k));grad=rng.normal(size=(p,k));pen=penalty(p)
    want=[]
    H=np.block([[G,C],[C.T,Q]])+np.diag(np.r_[pen,np.full(q,.5)])
    rhs=np.vstack([grad,h])
    for _ in range(10):
        ix=list(range(p))+[p+j for j in want]
        B=H[np.ix_(ix,ix)]
        score=[]
        for j in range(q):
            if j in want:continue
            v=H[ix,p+j]
            z=rhs[p+j]-v@np.linalg.solve(B,rhs[ix])
            den=H[p+j,p+j]-v@np.linalg.solve(B,v)
            score.append((float(z@z/den),j))
        want.append(max(score)[1])
    assert greedy_moments(G,C,Q,h,grad,pen,10)==want


def test_native_encoding_rejects_unsupported_and_bad_buffers(monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP","1")
    rng=np.random.default_rng(21466);X=rng.normal(size=(200,3));g=Recipes(X);C=g.coords(X)
    rec=("proj",0,np.array([.5,.5,0.]),np.linspace(-1,1,5),np.arange(5.),0.,1.)
    assert encode_candidates([rec],3) is None
    np.testing.assert_allclose(CompiledDictionary([rec],3,g.eval)(C),g.matrix(C,[rec]))
    assert encode_candidates([("quad",-1,2)],3) is None
    assert encode_candidates([("tensor",0,0,1,5,np.ones(24),0.,1.)],3) is None
    with pytest.raises(ValueError):buckets(5,6,0)
    s=ShapeMoments(np.ones((200,2)),0)
    with pytest.raises(ValueError):s.spline(np.ones(199),None,5)
    with pytest.raises(ValueError):s.spline(np.ones(200),np.ones(199),5)
    with pytest.raises(ValueError):s.spline(np.ones(200),None,18)
    with pytest.raises(ValueError):dense_sketch(np.ones((2,3)),np.array([0,3],np.int32),np.ones(2),2)


@pytest.mark.parametrize("mode",["compiled","moment"])
def test_full_fit_objective_and_portable(mode,monkeypatch,tmp_path):
    rng=np.random.default_rng(21467);n=21000;X=rng.uniform(-1,1,(n+400,5))
    Y=np.c_[4*np.sin(9*X[:,0])*np.cos(3*X[:,1]),2*np.sin(6*X[:,2])+X[:,0]*X[:,1]]
    Y+=rng.normal(size=Y.shape)*.08
    monkeypatch.setenv("CERM_MULTIOUTPUT_214","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_213","shared")
    a=CERMRegressor(random_state=21467).fit(X[:n],Y[:n])
    monkeypatch.setenv("CERM_MULTIOUTPUT_214",mode)
    if mode=="moment":
        from cerm._internal.structured import informative_pilot
        def forbidden(*args,**kwargs):raise AssertionError("discovery sample selection was invoked")
        monkeypatch.setattr(informative_pilot,"discovery_sample",forbidden)
    m=CERMRegressor(random_state=21467).fit(X[:n],Y[:n])
    diag=m.fit_diagnostics_
    assert diag["logarithmic_pilot"] and diag["search_rows"]==pilot_rows(n)
    assert diag["multioutput_structure"]=="accepted"
    if mode=="moment":
        assert all(z["method"]=="moment" and z["sketch_rows"]<=768 for z in diag["discovery213"])
        assert sum(z["reused_shapes"] for z in diag["discovery213"])>0
    else:
        np.testing.assert_allclose(a.predict(X[n:]),m.predict(X[n:]),atol=1e-10,rtol=1e-10)
    A=m._engine_.basis.transform(X[:n]);b=m._engine_.beta
    grad=A.T@(A@b-Y[:n])+penalty(len(b))[:,None]*b
    assert np.max(abs(grad))<1e-7
    p=m.predict(X[n:])
    np.testing.assert_allclose(p,load_portable(m.export(tmp_path/"m.cerm")).predict(X[n:]),atol=1e-12,rtol=1e-12)


def test_validation_labels_do_not_enter_first_sketch(monkeypatch):
    from cerm._internal.structured import moment_discovery
    rng=np.random.default_rng(21468);n=1200;seed=21468;X=rng.normal(size=(n,6))
    Y=np.c_[X[:,0]*X[:,1],np.sin(3*X[:,2])]+.2*rng.normal(size=(n,2))
    perm=np.random.default_rng(seed+2092).permutation(n);a,b=perm[:960],perm[960:]
    orig=moment_discovery.ShapeMoments;seen=[]
    def capture(r,s,*args,**kwargs):
        if s==seed+2091:seen.append(r.copy())
        return orig(r,s,*args,**kwargs)
    monkeypatch.setattr(moment_discovery,"ShapeMoments",capture)
    fit_multioutput_profile(X,Y,seed,"log",selection_only=True,discovery="moment")
    Y2=Y.copy();Y2[b]+=100*rng.normal(size=(len(b),2))
    fit_multioutput_profile(X,Y2,seed,"log",selection_only=True,discovery="moment")
    assert len(seen)==2 and len(seen[0])==len(a)
    np.testing.assert_array_equal(seen[0],seen[1])


def test_small_and_weighted_fallback(monkeypatch):
    rng=np.random.default_rng(21469);X=rng.normal(size=(500,5));Y=X[:,:2]+.1*rng.normal(size=(500,2))
    monkeypatch.setenv("CERM_MULTIOUTPUT_214","moment")
    m=CERMRegressor().fit(X,Y)
    assert not m.fit_diagnostics_["logarithmic_pilot"]
    assert m.fit_diagnostics_["discovery213"][0]["sketch_rows"]==400
    m=CERMRegressor().fit(X,Y,sample_weight=np.linspace(.5,1.5,len(X)))
    assert m.fit_diagnostics_["weighted"] and "discovery213" not in m.fit_diagnostics_
