"""Independent support factor, original ridge, and nested renderer oracles."""
import numpy as np
import pytest
from cerm import CERMRegressor, load_portable
from cerm._internal.structured.growth import Recipes
from cerm._internal.structured.multioutput_basis import ProfileBasis
from cerm._internal.structured.matrixfree216 import (
    overlap_plan,local_support,OverlapMoments,solve_overlap,whitened_cg,
)
from cerm._internal.structured.nested_render216 import NestedRenderer
from cerm._internal.structured.moment_ledger import MomentLedger
from cerm._internal.structured.logarithmic_search import final_moments,uniform_pilot,pilot_rows
from cerm._internal.structured.guarded_basis import penalty
from cerm._internal.structured.linear_algebra import chol,inv


@pytest.fixture(autouse=True)
def isolate_stage216(monkeypatch):
    monkeypatch.setenv("CERM_MULTIOUTPUT_217","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_218","off")


def dictionary(X,rich=False):
    rng=np.random.default_rng(21671);b=ProfileBasis(21671);g=b.grammar=Recipes(X)
    d=X.shape[1];w=np.eye(d)[0]
    recs=[("one",),("rank",0),("raw",0),("raw",1),("hinge",0,.375),
          ("hinge",0,.625),("quad",0,0),("quad",0,1)]
    for mode in (0,1):
        for j in range(3):
            for k in (5,9):
                recs.append(("tensor",mode,0,1,k,rng.normal(size=k*k),0.,1.))
            recs.append(("proj",mode,w,np.array([-1.,-.37,.1,.58,1.]),
                         rng.normal(size=5),.1,1.))
    # Clipping and genuinely multidirectional projections must not be
    # silently treated as linear interpolation on a single coordinate.
    recs.append(("tensor",0,0,1,5,rng.normal(size=25),0.,.02))
    recs.append(("proj",0,w,np.linspace(-1,1,5),rng.normal(size=5),0.,.02))
    recs.append(("proj",0,np.ones(d)/np.sqrt(d),np.linspace(-1,1,5),rng.normal(size=5),0.,1.))
    if rich:
        for j in range(3):
            for q in range(48):
                k=9 if q%2 else 17
                recs.append(("proj",0,np.eye(d)[j],np.linspace(-1,1,k),rng.normal(size=k),0.,1.))
    g.active=recs;b.width_=len(recs)
    return b


@pytest.mark.parametrize("rich",[False,True])
def test_common_grid_prolongation_and_orthogonal_projection(rich):
    rng=np.random.default_rng(21672);X=rng.normal(size=(800,5))
    X[:,3]=(X[:,3]>0);X[:,4]=1.;b=dictionary(X[:600],rich)
    g=b.grammar;C0=g.coords(X);A=b.transform(X)
    specs,other,C,T,s=overlap_plan(g.active,g.d)
    assert {len(grid) for _,_,grid,_,_ in specs}
    assert all(j in other for j in range(len(g.active)-3-(144 if rich else 0),len(g.active)-(144 if rich else 0)))
    B=np.zeros((len(X),C.shape[0]));B[:,:len(other)]=A[:,other]
    for key,cols,grid,coef,off in specs:
        for ids,w in local_support(key,grid,C0):B[np.arange(len(X)),off+ids]+=w
    assert np.max(np.count_nonzero(B,axis=1))<=s
    np.testing.assert_allclose(B@C.toarray(),A,atol=2e-12,rtol=2e-12)
    T=T.toarray();D=C.toarray()
    np.testing.assert_allclose(T.T@T,np.eye(T.shape[1]),atol=2e-12)
    np.testing.assert_allclose(D@T@T.T,D,atol=2e-12)
    if rich:assert T.shape[1]<T.shape[0]
    else:assert T.shape[1]==T.shape[0]
    # Every compressed group has equal ridge weights; intercept is
    # never mixed with other directions.
    P=T.T@(penalty(len(A.T))[:,None]*T)
    np.testing.assert_allclose(P,np.diag(np.diag(P)),atol=2e-12)


@pytest.mark.parametrize("native",["0","1"])
def test_exact_overlap_rhs_and_operator(native,monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP",native)
    rng=np.random.default_rng(21673);X=rng.normal(size=(1400,5));Y=rng.normal(size=(len(X),3))
    ids=uniform_pilot(len(X),311,21673);b=dictionary(X[ids],True)
    O=OverlapMoments(b,X,Y,ids,block=97)
    mask=np.ones(len(X),bool);mask[ids]=False;A=b.transform(X[mask])
    beta=rng.normal(size=(A.shape[1],3))
    np.testing.assert_allclose(O.rhs,A.T@Y[mask],atol=1e-10,rtol=1e-12)
    np.testing.assert_allclose(O.normal(beta),A.T@(A@beta),atol=1e-8,rtol=1e-12)
    assert O.n==len(X)-len(ids)
    with pytest.raises(MemoryError):OverlapMoments(b,X,Y,ids,cap_bytes=1)
    with pytest.raises(ValueError):OverlapMoments(b,X,Y,ids[::-1])


@pytest.mark.parametrize("direct",[False,True])
def test_compressed_solve_against_original_ridge(direct):
    rng=np.random.default_rng(21674);X=rng.normal(size=(3000,5))
    Y=np.c_[np.sin(4*X[:,0]),X[:,0]*X[:,1],np.zeros(len(X))]+.1*rng.normal(size=(len(X),3))
    Y[:,2]=0.
    ids=uniform_pilot(len(X),700,21674);b=dictionary(X[ids],True)
    A=b.transform(X);P=A[ids];M=MomentLedger(P.T@P,P.T@Y[ids],len(ids))
    exact=inv(chol(A.T@A+np.diag(penalty(A.shape[1]))),A.T@Y)
    result,d=solve_overlap(b,X,Y,ids,M,direct=direct,max_iter=80)
    assert result is not None and d["matrixfree216"]=="converged"
    assert d["overlap_reduced_width"]<A.shape[1]
    assert d["iterative_solver"]==("overlap_direct" if direct else "overlap_cg")
    z=result[0]
    np.testing.assert_allclose(A@z,A@exact,atol=2e-8,rtol=2e-8)
    np.testing.assert_allclose(z,exact,atol=2e-8,rtol=2e-8)
    np.testing.assert_array_equal(z[:,2],np.zeros(len(z)))
    assert np.max(abs(A.T@(A@z-Y)+penalty(len(z))[:,None]*z))<1e-6


def test_solver_gates_and_budget():
    rng=np.random.default_rng(21675);X=rng.normal(size=(1200,5));Y=rng.normal(size=(len(X),2))
    ids=uniform_pilot(len(X),400,21675);b=dictionary(X[ids]);P=b.transform(X[ids])
    M=MomentLedger(P.T@P,P.T@Y[ids],len(ids))
    for kw,status in (({"adaptive":True},"overlap_gate"),({"cap_bytes":1},"cache_budget"),({"max_iter":0},"iteration_budget")):
        z,d=solve_overlap(b,X,Y,ids,M,**kw)
        assert z is None and d["matrixfree216"]==status
    with pytest.raises(ValueError):solve_overlap(b,X,Y,ids[:-1],M)


def test_whitened_solver_independent_spd_and_zero_rhs():
    rng=np.random.default_rng(21676);A=rng.normal(size=(200,30))
    G=A.T@A+np.eye(30);H=rng.normal(size=(30,4));H[:,2]=0.
    L=chol(G+2*np.eye(30))
    z,it,err=whitened_cg(lambda x:G@x,H,L,max_iter=40)
    assert z is not None and err<4e-12
    np.testing.assert_allclose(z,np.linalg.solve(G,H),atol=1e-12)
    assert it>0


@pytest.mark.parametrize("native",["0","1"])
def test_nested_renderer_parity_and_fallback(native,monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP",native)
    rng=np.random.default_rng(21677);X=rng.normal(size=(1200,5))
    X[:,3]=(X[:,3]>0);X[:,4]=1.
    X[-3:,:3]=[[-100.,0.,100.],[100.,-100.,0.],[0.,100.,-100.]]
    b=dictionary(X[:1000]);g=b.grammar
    # Unsupported multivariate/nonuniform recipes fall back.
    f=NestedRenderer(g);assert f.fn is None
    np.testing.assert_allclose(f(X),b.transform(X),atol=2e-12)
    recs=[]
    for r in g.active:
        if r[0]=="proj":
            if np.count_nonzero(r[2])!=1:continue
            r=(*r[:3],np.linspace(r[3][0],r[3][-1],len(r[3])),*r[4:])
        recs.append(r)
    g.active=recs
    f=NestedRenderer(g)
    np.testing.assert_allclose(f(X),b.transform(X),atol=2e-12,rtol=2e-12)
    # Native compiler is optional; explicitly check actual C++ when loaded.
    if native=="1" and f.render.fn is not None:assert f.fn is not None
    assert f.tables is not None
    for a,u in ((0,13),(13,600),(600,len(X))):
        np.testing.assert_allclose(f(X[a:u]),b.transform(X[a:u]),atol=2e-12)
    # A deliberately nonnested grid must take the established evaluator.
    g.rawknots[0]=(np.array([g.cdfs[0][0][0],.123456789,g.cdfs[0][0][-1]]),np.array([0.,.5,1.]))
    f=NestedRenderer(g)
    assert f.tables is None and f.fn is None
    np.testing.assert_allclose(f(X),b.transform(X),atol=2e-12)


@pytest.mark.parametrize("mode",["fused","auto","overlap"])
def test_public_routes_preserve_ledger_predictions(mode,monkeypatch,tmp_path):
    rng=np.random.default_rng(21678);n=21000;X=rng.uniform(-1,1,(n+400,5))
    Y=np.c_[4*np.sin(9*X[:,0])*np.cos(3*X[:,1]),2*np.sin(6*X[:,2])+X[:,0]*X[:,1]]
    Y+=rng.normal(size=Y.shape)*.08
    monkeypatch.setenv("CERM_MULTIOUTPUT_216","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_215","moment")
    a=CERMRegressor(random_state=21678).fit(X[:n],Y[:n])
    monkeypatch.setenv("CERM_MULTIOUTPUT_216",mode)
    b=CERMRegressor(random_state=21678).fit(X[:n],Y[:n]);d=b.fit_diagnostics_
    assert d["exact_moment_ledger"] and d["reused_fit_rows"]==pilot_rows(n)
    if mode=="auto":assert d["matrixfree216"]=="overlap_gate"
    if mode=="overlap":assert d["matrixfree216"]=="converged"
    V=b._engine_.basis.transform(X[:n]);z=b._engine_.beta
    assert np.max(abs(V.T@(V@z-Y[:n])+penalty(len(z))[:,None]*z))<1e-6
    p=b.predict(X[n:])
    np.testing.assert_allclose(p,a.predict(X[n:]),atol=2e-8,rtol=2e-8)
    np.testing.assert_allclose(p,load_portable(b.export(tmp_path/"m.cerm")).predict(X[n:]),atol=1e-12)


def test_fallback_after_failed_overlap(monkeypatch):
    from cerm._internal.structured import matrixfree216
    rng=np.random.default_rng(21679);n=21000;X=rng.normal(size=(n,5));Y=np.c_[X[:,0]*X[:,1],np.sin(4*X[:,2])]
    monkeypatch.setenv("CERM_MULTIOUTPUT_215","moment")
    monkeypatch.setenv("CERM_MULTIOUTPUT_216","off")
    a=CERMRegressor().fit(X,Y)
    monkeypatch.setattr(matrixfree216,"solve_overlap",lambda *a,**k:(None,{"matrixfree216":"iteration_budget"}))
    monkeypatch.setenv("CERM_MULTIOUTPUT_216","auto")
    b=CERMRegressor().fit(X,Y)
    assert b.fit_diagnostics_["matrixfree216"]=="iteration_budget"
    np.testing.assert_allclose(b.predict(X[:500]),a.predict(X[:500]),atol=1e-10)
    small=CERMRegressor().fit(X[:1000],Y[:1000])
    assert small.fit_diagnostics_["matrixfree216"]=="full_row"
    w=CERMRegressor().fit(X[:1000],Y[:1000],sample_weight=np.linspace(.5,1.5,1000))
    assert w.fit_diagnostics_["weighted"] and "matrixfree216" not in w.fit_diagnostics_
