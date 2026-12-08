"""Exact shared coarse/fine moments and unified mixed-block selection."""
import numpy as np
import pytest
from cerm import CERMRegressor,load_portable
from cerm._internal.structured.growth import hats,lattice,Recipes
from cerm._internal.structured.linear_algebra import chol,inv
from cerm._internal.structured.guarded_basis import penalty
from cerm._internal.structured.moment_discovery import ShapeMoments,dense_sketch
from cerm._internal.structured.multioutput_basis import ProfileBasis
from cerm._internal.structured.shared_spaces217 import parent_families
from cerm._internal.structured.unified_spaces218 import (
    FamilyLedger,prolongation,collect,block_order,grow_unified,
)
from cerm._internal.structured.logarithmic_search import pilot_rows
from cerm._internal.structured.local_refit217 import node_plan


@pytest.mark.parametrize("native",["0","1"])
@pytest.mark.parametrize("tensor,k",[(False,17),(True,9),(True,17)])
def test_prolongation_and_reused_fine_geometry(native,tensor,k,monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP",native)
    r=np.random.default_rng(21861);n=937
    t=r.uniform(-.1,1.1,n);t[:4]=[0.,.25,.5,1.]
    u=r.uniform(-.1,1.1,n) if tensor else None
    R=r.normal(size=(n,4));R[:,0]=0.
    key=("pair",0,0,1) if tensor else ("axis",0,0)
    ledger=FamilyLedger(21861)
    coarse=(k+1)//2
    F=lattice(t,u,k) if tensor else hats(t,k)
    B=lattice(t,u,coarse) if tensor else hats(t,coarse)
    P=prolongation(coarse,tensor)
    np.testing.assert_allclose(F@P,B,atol=2e-15)
    assert np.max(np.diff(P.indptr))<=(4 if tensor else 2)
    for rr in (R,R+.25*r.normal(size=R.shape)):
        shape=ShapeMoments(rr,21861)
        stats=ledger.scan(rr,key,t,u,k)
        levels=ledger.detailed(shape,key,t,u,k,stats)
        for (res,G,H,S),A in zip(levels,(B,F)):
            np.testing.assert_allclose(G,A.T@A,atol=2e-12,rtol=2e-12)
            np.testing.assert_allclose(H,A.T@rr,atol=2e-12,rtol=2e-12)
            np.testing.assert_allclose(S,dense_sketch(A,shape.ids,shape.sign,shape.b),atol=2e-12)
    assert ledger.scans==ledger.hits==ledger.sketch_scans==ledger.sketch_hits==1
    assert ledger.restrictions==2 and ledger.peak<=ledger.cap
    assert all(len(v)==3 for v in ledger.cache.values())


def test_cache_budget_and_eviction():
    r=np.random.default_rng(21862);t=r.uniform(size=900);R=r.normal(size=(len(t),2))
    shape=ShapeMoments(R,21862);ledger=FamilyLedger(21862,cap_bytes=8192)
    for j in range(4):
        key=("axis",0,j);stats=ledger.scan(R,key,t,None,17)
        ledger.detailed(shape,key,t,None,17,stats)
        assert ledger.bytes<=8192 and ledger.peak<=8192
    assert ledger.sketch_scans==4
    empty=FamilyLedger(21862,cap_bytes=0)
    stats=empty.scan(R,("axis",0,0),t,None,17)
    a=empty.detailed(shape,("axis",0,0),t,None,17,stats)
    assert empty.bytes==0 and not empty.cache
    np.testing.assert_allclose(a[-1][1],hats(t,17).T@hats(t,17),atol=1e-10)


@pytest.mark.parametrize("native",["0","1"])
def test_mixed_candidates_share_exact_rhs_and_sketch(native,monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP",native)
    r=np.random.default_rng(21863);X=r.normal(size=(1100,6));X[:,5]=0.
    g=Recipes(X);g.active=[("one",),("raw",0),("rank",0)]
    C=g.coords(X);R=np.c_[np.sin(5*X[:,0]),X[:,1]*X[:,2],np.zeros(len(X))]
    ledger=FamilyLedger(21863);levels=parent_families(g.active,g.d)
    shape,pool,info=collect(C,R,g,levels,set(),ledger,round_id=0,mode="balanced",power=.5)
    assert info["detailed_families"]<=12 and len(pool)<=64
    kinds={v.kind for v in pool}
    assert {"direction","patch","primitive"}<=kinds
    # Every candidate is evaluated with the exact shipped grammar.
    for v in pool:
        A=g.matrix(C,v.recs)
        np.testing.assert_allclose(v.norm,np.sum(A*A,axis=0),atol=2e-9,rtol=2e-12)
        np.testing.assert_allclose(v.rhs,A.T@R,atol=2e-9,rtol=2e-12)
        np.testing.assert_allclose(v.sketch,dense_sketch(A,shape.ids,shape.sign,shape.b),atol=2e-10)
        if v.kind=="patch":assert node_plan(v.recs,g.d) is not None
    # Selected nodes cannot be proposed again at the same resolution.
    banned={(v.key,v.k,j) for v in pool if v.kind=="patch" for j in v.nodes}
    _,pool,_=collect(C,R,g,levels,banned,ledger,round_id=1,mode="balanced",power=.5)
    assert not any((v.key,v.k,j) in banned for v in pool for j in v.nodes)


def test_joint_mixed_block_greedy_against_dense_schur_oracle():
    r=np.random.default_rng(21864);Z=r.normal(size=(300,47));Z[:,3:7]=Z[:,7:11]+.01*Z[:,3:7]
    Q=Z.T@Z;h=r.normal(size=(47,3))
    widths=(1,1,1,4,4,9,1,1,9,1,3,4,8)
    ends=np.r_[0,np.cumsum(widths)];assert ends[-1]==47
    groups=[np.arange(a,b) for a,b in zip(ends[:-1],ends[1:])]
    H=Q+.5*np.eye(len(Q));used=[];chosen=[];limit=25
    while True:
        scores=[]
        for i,ix in enumerate(groups):
            if i in chosen or len(used)+len(ix)>limit:continue
            if used:
                A=H[np.ix_(used,used)];B=H[np.ix_(used,ix)]
                S=H[np.ix_(ix,ix)]-B.T@np.linalg.solve(A,B)
                v=h[ix]-B.T@np.linalg.solve(A,h[used])
            else:S=H[np.ix_(ix,ix)];v=h[ix]
            gain=float(np.sum(v*np.linalg.solve(S,v)))
            scores.append((gain/np.sqrt(len(ix)),i,gain))
        if not scores:break
        _,i,gain=max(scores)
        chosen.append(i);used.extend(groups[i])
    got=block_order(Q,h,groups,limit)
    assert [i for i,_,_ in got]==chosen
    assert sum(len(groups[i]) for i,_,_ in got)<=limit


def data(n,seed,outputs=2):
    r=np.random.default_rng(seed);X=r.normal(size=(n,8));u,v=X[:,0],X[:,1]
    F=np.c_[4*np.exp(-((u-1.5)**2+(v+.7)**2)/.3),np.sin(5*X[:,2]),
            X[:,3]*X[:,4],np.cos(3*X[:,5])*np.sin(2*X[:,6])]
    Y=F@r.normal(size=(4,outputs))+.12*r.normal(size=(n,outputs))
    return X,Y


@pytest.mark.parametrize("mode,cap,rounds",[("lean",48,2),("balanced",72,3)])
def test_public_unified_fit_original_ridge_and_portable(mode,cap,rounds,monkeypatch,tmp_path):
    monkeypatch.setenv("CERM_MULTIOUTPUT_218",mode)
    X,Y=data(21400,21865);n=21000
    m=CERMRegressor(random_state=21865).fit(X[:n],Y[:n]);d=m.fit_diagnostics_
    assert d["logarithmic_pilot"] and d["search_rows"]==pilot_rows(n)
    assert d["exact_moment_ledger"] and d["reused_fit_rows"]+d["refit_rows"]==n
    assert 0<d["extra_shapes"]<=cap and len(d["unified218"])<=rounds
    assert d["space_nodes"]>0 and d["learned_directions218"]>0
    assert d["space_nodes"]+d["learned_directions218"]+d["primitives218"]==d["extra_shapes"]
    assert d["geometry_cache_bytes218"]<=48*1024**2
    q=d["space_nodes"];g=m._engine_.basis.grammar
    assert node_plan(g.active[-q:],g.d) is not None
    if q>=8:assert d["local_refit217"]=="converged"
    seen=[]
    for info in d["unified218"]:
        for c in info.get("selected",[]):
            if c["kind"]=="patch":seen.extend((tuple(c["key"]),c["k"],i) for i in c["nodes"])
    assert len(seen)==len(set(seen))==q
    A=m._engine_.basis.transform(X[:n]);z=m._engine_.beta
    H=A.T@Y[:n];G=A.T@A
    np.testing.assert_allclose(z,inv(chol(G+np.diag(penalty(len(G)))),H),atol=2e-8,rtol=2e-8)
    assert np.max(abs(A.T@(A@z-Y[:n])+penalty(len(z))[:,None]*z))<=1e-7+1e-9*np.max(abs(H))
    p=m.predict(X[n:])
    np.testing.assert_allclose(p,load_portable(m.export(tmp_path/"unified.cerm")).predict(X[n:]),atol=1e-12)


def test_full_row_weighted_and_failed_sparse_fallback(monkeypatch):
    from cerm._internal.structured import local_refit217 as lr
    X,Y=data(21000,21865);monkeypatch.setenv("CERM_MULTIOUTPUT_218","balanced")
    a=CERMRegressor(random_state=21865).fit(X,Y)
    assert a.fit_diagnostics_["local_refit217"]=="converged"
    monkeypatch.setattr(lr,"local_complement",lambda *a,**k:(None,{"local_refit217":"certificate_failure"}))
    b=CERMRegressor(random_state=21865).fit(X,Y)
    assert b.fit_diagnostics_["local_refit217"]=="certificate_failure"
    np.testing.assert_allclose(a.predict(X[:500]),b.predict(X[:500]),atol=2e-8,rtol=2e-8)
    m=CERMRegressor().fit(X[:1000],Y[:1000])
    assert not m.fit_diagnostics_["logarithmic_pilot"] and "local_refit217" not in m.fit_diagnostics_
    w=CERMRegressor().fit(X[:1000],Y[:1000],sample_weight=np.linspace(.5,1.5,1000))
    assert w.fit_diagnostics_["weighted"] and "unified218" not in w.fit_diagnostics_


def test_validation_labels_do_not_enter_first_pool_and_numerical_stop(monkeypatch):
    from cerm._internal.structured import unified_spaces218 as us
    X,Y=data(1500,21866);a=np.arange(1200);b=np.arange(1200,len(X))
    seen=[];original=us.rank
    def capture(*args,**kw):
        selected=original(*args,**kw)
        seen.append([(z.kind,z.key,z.k,z.nodes) for z in selected])
        return selected
    monkeypatch.setattr(us,"rank",capture)
    monkeypatch.setattr(us,"accept",lambda *a:(False,0.,1.))
    def state():
        base=ProfileBasis(21866);A,C,G,H=base.compile(X[a],Y[a],reuse_moments=True)
        g=base.grammar;D=g.coords(X[b]);B=g.matrix(D,g.active)
        L=chol(G+np.diag(penalty(len(G))));z=inv(L,H)
        return base,A,B,C,D,G,H,L,z
    for Yb in (Y[b],Y[b]+50):
        basis,A,B,C,D,G,H,L,z=state()
        result,d=grow_unified(basis,A,B,C,D,Y[a],Yb,G,H,L,z,21866,
                              selection_only=True,mode="balanced",started_at=0.)
        assert result is None and d["space_nodes"]==0
    assert seen[0]==seen[1] and seen[0]
    def fail(*a,**kw):raise np.linalg.LinAlgError("test")
    monkeypatch.setattr(us,"rank",fail)
    basis,A,B,C,D,G,H,L,z=state()
    result,d=grow_unified(basis,A,B,C,D,Y[a],Y[b],G,H,L,z,21866,
                          selection_only=True,mode="lean",started_at=0.)
    assert result is None and d["unified218"][0]["status"]=="numerical_or_workspace_stop"
